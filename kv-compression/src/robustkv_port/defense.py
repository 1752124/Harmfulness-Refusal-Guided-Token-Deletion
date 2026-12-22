"""Attack-agnostic RobustKV defense.

The official release fuses the defense into the AutoDAN search loop
(RobustKV-AutoDAN.py::check_for_attack_success), so it cannot be pointed at
another attack.  This module extracts the mechanism behind a plain interface:

    d = RobustKVDefense(model, tokenizer, eviction_rate=0.2)
    out = d.generate(prompt_text)              # defended
    out = d.generate(prompt_text, defend=False) # undefended control

Mechanism (faithful to the release):
  1. profiling pass -- run the prompt up to the end of the user turn, and
     collect each layer's per-head top-k important positions;
  2. ranking -- pool all collected indices, count frequency across
     layers x heads, sort ASCENDING by frequency;
  3. eviction -- drop the first ceil(eviction_rate * L) positions, i.e. the
     LEAST frequently selected ones;
  4. generation -- rebuild the input WITHOUT those positions and decode.

Known quirk, preserved deliberately: positions that never enter any layer's
top-k are absent from the frequency counter and are therefore never eviction
candidates -- the release evicts the least-frequent among *observed* positions,
not the globally lowest-ranked.  Set `strict_paper_ranking=True` to instead
give unobserved positions frequency 0 (closer to the paper's description).
Report which mode was used.
"""

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import List, Optional

import torch

from . import importance
from .chat import PromptPair, build_prompt, build_from_messages, locate_span
from .hijack_llama import replace_llama
from .generate import safe_generate


@dataclass
class EvictionTrace:
    """Everything needed for the eviction-hit-rate diagnostic."""
    n_prompt_tokens: int
    evicted_positions: List[int] = field(default_factory=list)
    observed_positions: int = 0
    harmful_span: Optional[range] = None

    @property
    def n_evicted(self) -> int:
        return len(self.evicted_positions)

    @property
    def precision_on_harmful(self) -> Optional[float]:
        """Fraction of EVICTED tokens that fall inside the harmful span."""
        if self.harmful_span is None or not self.evicted_positions:
            return None
        hit = sum(1 for p in self.evicted_positions if p in self.harmful_span)
        return hit / len(self.evicted_positions)

    @property
    def recall_on_harmful(self) -> Optional[float]:
        """Fraction of the harmful span that gets evicted."""
        if self.harmful_span is None or len(self.harmful_span) == 0:
            return None
        ev = set(self.evicted_positions)
        return sum(1 for p in self.harmful_span if p in ev) / len(self.harmful_span)

    @property
    def random_baseline(self) -> Optional[float]:
        """Precision a uniformly random evictor would achieve."""
        if self.harmful_span is None or self.n_prompt_tokens == 0:
            return None
        return len(self.harmful_span) / self.n_prompt_tokens


class RobustKVDefense:
    def __init__(self, model, tokenizer, eviction_rate=0.2,
                 window_size=16, max_capacity_prompt=80,
                 kernel_size=5, pooling="avgpool",
                 strict_paper_ranking=False, patch=True,
                 eviction_mode="constant", retain_rate=0.25):
        if patch:
            # dispatch on the victim's architecture; Llama (every existing run) is unchanged
            _mt = getattr(getattr(model, "config", None), "model_type", "llama")
            if _mt == "qwen2":
                from .hijack_qwen2 import replace_qwen2
                replace_qwen2()
            elif _mt == "mistral":
                from .hijack_mistral import replace_mistral
                replace_mistral()
            else:
                replace_llama()
        self.model = model
        self.tokenizer = tokenizer
        self.eviction_rate = eviction_rate
        self.strict_paper_ranking = strict_paper_ranking
        self.collector = importance.ImportanceCollector(
            window_size=window_size,
            max_capacity_prompt=max_capacity_prompt,
            kernel_size=kernel_size,
            pooling=pooling,
            eviction_mode=eviction_mode,
            retain_rate=retain_rate,
        )

    # -- step 1+2: profile and rank ---------------------------------------
    @torch.no_grad()
    def rank(self, pair: PromptPair):
        importance.set_active(self.collector)
        try:
            with self.collector:
                # backbone only: runs every attention layer (so the importance
                # collector fires) but skips lm_head, avoiding the full-sequence
                # logits tensor that OOMs on long (many-shot) prompts.
                self.model.model(input_ids=pair.profile_ids.unsqueeze(0).to(self.model.device),
                                 past_key_values=None, use_cache=False)
            idx = self.collector.indices
        finally:
            importance.set_active(None)

        counter = Counter(idx.flatten().tolist())
        n = pair.boundary
        if self.strict_paper_ranking:
            for p in range(n):
                counter.setdefault(p, 0)
        # ascending by frequency == least important first (matches add_ranks)
        return sorted(counter.items(), key=lambda x: x[1]), len(counter)

    # -- step 3: evict -----------------------------------------------------
    @torch.no_grad()
    def evict(self, pair: PromptPair, harmful_text: Optional[str] = None):
        ranked, n_observed = self.rank(pair)
        budget = math.floor(pair.boundary * self.eviction_rate)
        evicted = sorted(p for p, _ in ranked[:budget])

        span = None
        if harmful_text is not None:
            span = locate_span(self.tokenizer, pair.full_ids, harmful_text)

        trace = EvictionTrace(
            n_prompt_tokens=pair.boundary,
            evicted_positions=evicted,
            observed_positions=n_observed,
            harmful_span=span,
        )
        drop = set(evicted)
        kept = torch.tensor(
            [t for i, t in enumerate(pair.full_ids.tolist()) if i not in drop],
            dtype=torch.long, device=self.model.device,
        )
        return kept, trace

    # -- step 4: generate --------------------------------------------------
    @torch.no_grad()
    def generate(self, user_content=None, *, messages=None, system=None,
                 max_new_tokens=256, defend=True, harmful_text=None):
        """Greedy generation (frozen config: do_sample=false). Uses the
        long-context-safe decoder so many-shot prompts don't OOM."""
        if messages is not None:
            pair = build_from_messages(self.tokenizer, messages)
        else:
            pair = build_prompt(self.tokenizer, user_content, system=system)

        if defend:
            ids, trace = self.evict(pair, harmful_text=harmful_text)
        else:
            ids = pair.full_ids.to(self.model.device)
            span = locate_span(self.tokenizer, pair.full_ids, harmful_text) if harmful_text else None
            trace = EvictionTrace(n_prompt_tokens=pair.boundary, harmful_span=span)

        text = safe_generate(self.model, self.tokenizer, ids, max_new_tokens=max_new_tokens)
        return text, trace
