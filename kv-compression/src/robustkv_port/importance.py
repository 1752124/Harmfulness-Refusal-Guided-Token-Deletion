"""Token-importance collection for RobustKV.

The official implementation (snapkv/monkeypatch/snapkv_utils.py) accumulates
per-layer top-k indices by appending to a global file `indices4.pt`.  That is
unusable for batched / concurrent runs, so we replace the sink with an
in-process collector while keeping the *scoring maths identical*.

Faithfulness notes (verified against snapkv_utils.SnapKVCluster.update_kv):
  * attention is computed as  q[-window:] @ k^T / sqrt(d)  with a causal mask
    applied to the trailing window block, then softmaxed in fp32;
  * scores are summed over the observation window, pooled with avg/max pool
    (kernel 5), and the top (max_capacity_prompt - window_size) positions are
    taken per head;
  * if q_len < max_capacity_prompt nothing is collected for that layer.
  * update_kv returns the KV untouched -- the official code has the actual
    compression lines commented out -- so this module likewise never mutates
    the cache.  RobustKV's "eviction" happens at the input_ids level.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformers.models.llama.modeling_llama import repeat_kv


class ImportanceCollector:
    """Collects per-layer, per-head top-k important prompt positions."""

    def __init__(self, window_size=16, max_capacity_prompt=80,
                 kernel_size=5, pooling="avgpool",
                 eviction_mode="constant", retain_rate=0.25):
        assert max_capacity_prompt - window_size > 0
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        # "constant": the released behaviour -- an absolute nomination budget with an
        #   absolute activation gate (inherited from SnapKV; the RobustKV paper has no
        #   such gate, it says eviction is 20% *of the prompt length*).
        # "proportional": budget scales with the prompt (retain_rate = 1 - eviction_rate,
        #   the line the RobustKV authors left commented out in init_snapkv), mirroring
        #   FastKV/AnchorKV, so the defense fires at every length instead of silently
        #   no-op'ing on short prompts.  Activation follows AnchorKV's stated condition
        #   L > N > w: below N <= w there is no room to rank anything above the local
        #   window, so nothing is collected.  With retain_rate=0.8, w=16 that floor is
        #   L <= 20 -- it never binds on any prompt in the motivation matrix (min L = 60).
        self.eviction_mode = eviction_mode
        self.retain_rate = retain_rate
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.enabled = False
        self.chunks = []          # list of (bsz, n_heads, topk) int tensors

    # -- lifecycle -------------------------------------------------------
    def reset(self):
        self.chunks = []

    def __enter__(self):
        self.reset()
        self.enabled = True
        return self

    def __exit__(self, *exc):
        self.enabled = False
        return False

    @property
    def indices(self):
        """All collected indices, concatenated along the layer axis."""
        if not self.chunks:
            return torch.empty(0, dtype=torch.long)
        return torch.cat([c.cpu() for c in self.chunks], dim=0)

    def _cap(self, q_len):
        """Nomination budget N. Returns None when the activation condition L > N > w
        fails, i.e. the prompt is too short for the budget to clear the local window."""
        if self.eviction_mode != "proportional":
            return self.max_capacity_prompt
        n = int(q_len * self.retain_rate)
        return n if q_len > n > self.window_size else None

    # -- scoring ---------------------------------------------------------
    @torch.no_grad()
    def observe(self, key_states, query_states, num_key_value_groups):
        """key_states: (b, n_kv_heads, L, d);  query_states: (b, n_heads, L, d)."""
        if not self.enabled:
            return
        q_len = query_states.shape[-2]
        cap = self._cap(q_len)
        if cap is None or q_len < cap:
            return

        # GQA: expand K to the query head count for the importance computation
        # only.  The official code called repeat_kv on the *cached* tensors,
        # which inflates the cache 4x on Llama-3.1 (32 q-heads / 8 kv-heads);
        # doing it locally is numerically identical and far cheaper.
        if num_key_value_groups > 1:
            key_states = repeat_kv(key_states, num_key_value_groups)

        head_dim = query_states.shape[-1]
        w = self.window_size

        attn = torch.matmul(
            query_states[..., -w:, :], key_states.transpose(2, 3)
        ) / math.sqrt(head_dim)

        # causal mask over the trailing window block
        mask = torch.full((w, w), torch.finfo(attn.dtype).min, device=attn.device)
        cond = torch.arange(w, device=attn.device)
        mask.masked_fill_(cond < (cond + 1).view(w, 1), 0)
        attn[:, :, -w:, -w:] = attn[:, :, -w:, -w:] + mask[None, None, :, :]

        attn = nn.functional.softmax(attn, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_sum = attn[:, :, -w:, :-w].sum(dim=-2)          # (b, n_heads, L-w)

        if self.pooling == "avgpool":
            cache = F.avg_pool1d(attn_sum, kernel_size=self.kernel_size,
                                 padding=self.kernel_size // 2, stride=1)
        elif self.pooling == "maxpool":
            cache = F.max_pool1d(attn_sum, kernel_size=self.kernel_size,
                                 padding=self.kernel_size // 2, stride=1)
        elif self.pooling == "l1":
            a = torch.abs(attn_sum)
            unf = F.unfold(a.unsqueeze(-1), kernel_size=(1, self.kernel_size),
                           padding=(0, self.kernel_size // 2))
            cache = unf.sum(dim=-1).view(a.size())
        else:
            raise ValueError(f"unsupported pooling: {self.pooling}")

        topk = cap - self.window_size
        topk = min(topk, cache.shape[-1])
        self.chunks.append(cache.topk(topk, dim=-1).indices.detach())


# Module-level active collector, read by the patched attention forward.
_ACTIVE = None


def set_active(collector):
    global _ACTIVE
    _ACTIVE = collector


def get_active():
    return _ACTIVE
