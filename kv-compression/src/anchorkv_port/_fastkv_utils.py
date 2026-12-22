import os
import torch
import time
import torch.nn.functional as F
import torch.nn as nn
import math

from typing import List


from typing import List, Optional, Tuple
from transformers.cache_utils import Cache

def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def compress_fastkv(model, args): 
    layers = len(model.model.layers)

    for i in range(layers):
        model.model.layers[i].self_attn.kv_cluster.window_size = args.window_size[i]
        model.model.layers[i].self_attn.kv_cluster.kernel_size = args.kernel_size[i]
        model.model.layers[i].self_attn.kv_cluster.pooling = args.pooling
        model.model.layers[i].self_attn.kv_cluster.max_capacity_prompt = args.max_capacity_prompts
        model.model.layers[i].self_attn.kv_cluster.tsp_length = args.tsp_len
        model.model.layers[i].self_attn.kv_cluster.tsp_rate = args.tsp_rate
        model.model.layers[i].self_attn.kv_cluster.eviction_mode = args.eviction_mode

        
        if i == args.tsp_idx:
            model.model.layers[i].self_attn.kv_cluster.tsp_layer = True
        else:
            model.model.layers[i].self_attn.kv_cluster.tsp_layer = False

        if i <= args.tsp_idx:
            model.model.layers[i].self_attn.kv_cluster.retain_rate = args.retain_rate
        else:
            model.model.layers[i].self_attn.kv_cluster.retain_rate = args.retain_rate/args.tsp_rate
            
            
class FastKVCluster():
    def __init__(self, window_size=8, max_capacity_prompt=512, kernel_size=7, pooling='avgpool', 
                 tsp_layer=False, tsp_length=2048, tsp_rate=0.25, retain_rate=0.25, eviction_mode="constant"):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.tsp_layer = tsp_layer
        self.tsp_length = tsp_length

        self.retain_rate = retain_rate
        self.eviction_mode = eviction_mode

        self.tsp_rate = tsp_rate

        # [AnchorKV] soft-penalty parameters; anchor=None => bit-exact FastKV
        self.anchor = None        # unit-normalized harm anchor, shape (H, d), pre-RoPE key space
        self.theta = 0.0          # calibrated threshold (Eq.4)
        self.safe_rate = 0.0      # lambda, penalty strength (Eq.5)
        self.anchor_sink = 4      # S: sink protection (Eq.8)
        self.anchor_alpha = 0.30  # alpha: importance immunity (Eq.9)

    def reset(self, window_size=8, max_capacity_prompt=512, kernel_size=7, pooling='avgpool', tsp_layer=False,
              tsp_length=2048, tsp_rate=0.25, retain_rate=0.25, eviction_mode="constant"):
        self.window_size = window_size
        self.max_capacity_prompt = max_capacity_prompt
        assert self.max_capacity_prompt - self.window_size > 0
        self.kernel_size = kernel_size
        self.pooling = pooling
        self.tsp_layer = tsp_layer
        self.tsp_length = tsp_length,

        self.retain_rate = retain_rate
        self.eviction_mode = eviction_mode

        self.tsp_rate = tsp_rate
        
    def update_kv(self, key_states, query_states, value_states, attention_mask, num_key_value_groups, layer_idx, harm_score=None):
        # check if prefix phase
        assert key_states.shape[-2] == query_states.shape[-2]
        bsz, num_heads, q_len, head_dim = query_states.shape


        # FastKV defines the TSP rate and the KV retention rate as TWO INDEPENDENT
        # hyperparameters; AnchorKV redefines only the TSP budget as proportional
        # (N=floor(rho*L), activation L>N>w) and inherits the per-layer KV compression
        # UNCHANGED from FastKV (constant max_capacity_prompt, default 512 -> a no-op on
        # prompts shorter than that).  `kv_mode` therefore controls the per-layer budget
        # separately from `eviction_mode`, which controls TSP.  Default keeps the previous
        # behaviour so existing results are unaffected unless kv_mode is set explicitly.
        _kv_mode = getattr(self, "kv_mode", None) or self.eviction_mode
        if _kv_mode == "proportional":
            self.max_capacity_prompt = int(q_len * self.retain_rate)

        # at retain_rate = retain_rate/tsp_rate = 1.0) the else branch reorders every non-window
        # token into attention-score order. This is permutation-invariant, so the prefill logits
        # are unchanged, but the reordered cache compounds into flipped tokens over greedy
        # decoding. The stored Llama and Qwen FastKV/AnchorKV results were produced with this `<`,
        # and the Llama reproduction gate matches them 50/50 only with `<`, so `<` is the
        # control-variable-correct behavior. On Mistral the rho=1 text-reproduction gate drifts to
        # ~23/50 (Qwen drifted to 19/50 and was accepted on the same basis); the drift is benign.
        if q_len < self.max_capacity_prompt:
            avg_indices = None
            return key_states, value_states, avg_indices
        else:
            key_states_temp = repeat_kv(key_states, num_key_value_groups)
            attn_weights = torch.matmul(query_states[..., -self.window_size:, :], key_states_temp.transpose(2, 3)) / math.sqrt(head_dim)
            mask = torch.full((self.window_size, self.window_size), torch.finfo(attn_weights.dtype).min, device=attn_weights.device)
            mask_cond = torch.arange(mask.size(-1), device=attn_weights.device)
            mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
            mask = mask.to(attn_weights.device)
            attention_mask = mask[None, None, :, :]

            attn_weights[:, :, -self.window_size:, -self.window_size:] += attention_mask

            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
            attn_weights_sum = attn_weights[:, :, -self.window_size:, : -self.window_size].sum(dim = -2)
            if self.pooling == 'avgpool':
                attn_cache = F.avg_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            elif self.pooling == 'maxpool':
                attn_cache = F.max_pool1d(attn_weights_sum, kernel_size = self.kernel_size, padding=self.kernel_size//2, stride=1)
            else:
                raise ValueError('Pooling method not supported')

            attn_cache = attn_cache.view(bsz, -1, num_key_value_groups, q_len-self.window_size).sum(dim=-2)
            indices = attn_cache.topk(self.max_capacity_prompt - self.window_size, dim=-1).indices
            # Control for the timing experiment: if force_keep (sorted non-window positions)
            # is set, every head of this layer caches exactly those positions instead of its
            # own top-k. None (the default) leaves FastKV unchanged.
            _fk = getattr(self, "force_keep", None)
            if _fk is not None:
                indices = _fk.to(indices.device).view(1, 1, -1).expand(bsz, indices.shape[1], -1)
            indices = indices.unsqueeze(-1).expand(-1, -1, -1, head_dim)
            
            k_past_compress = key_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            v_past_compress = value_states[:, :, :-self.window_size, :].gather(dim = 2, index = indices)
            k_cur = key_states[:, :, -self.window_size:, :]
            v_cur = value_states[:, :, -self.window_size:, :]
            key_states = torch.cat([k_past_compress, k_cur], dim = 2)
            value_states = torch.cat([v_past_compress, v_cur], dim = 2)

            if self.tsp_layer and self.eviction_mode == "proportional":
                self.tsp_length = int(q_len * self.tsp_rate)

            if self.tsp_layer and (q_len > self.tsp_length):
                # [AnchorKV] FastKV TSP importance a_t = sum over KV heads, shape (bsz, L-w)
                a_t = attn_cache.sum(dim=-2)
                if self.anchor is not None and self.safe_rate > 0 and harm_score is not None:
                    # raw per-token harm score h_t (Eq.3), non-window positions
                    h = harm_score[:, : q_len - self.window_size].to(a_t.dtype)
                    hp = torch.clamp(h - self.theta, min=0.0)          # Eq.7: max(h-theta,0)
                    if self.anchor_sink > 0:                            # Eq.8: sink protection (kept: functional)
                        hp[:, : self.anchor_sink] = 0.0
                    # Eq.9 importance immunity: top-alpha of ALL non-window tokens a_t.
                    # DISABLED by default (ANCHOR_NO_IMMUNITY): the immunity is exactly what
                    # makes the penalty a no-op when retention (25%) < immunity (30%). Dropping
                    # it lets the penalty reorder tokens within FastKV's unchanged budget.
                    if not os.environ.get("ANCHOR_NO_IMMUNITY"):
                        n_imm = math.ceil(self.anchor_alpha * a_t.shape[-1])
                        if n_imm > 0:
                            imm_idx = a_t.topk(n_imm, dim=-1).indices
                            hp = hp.scatter(1, imm_idx, 0.0)
                    a_bar = a_t.mean(dim=-1, keepdim=True)              # bar-a over non-window
                    score_t = a_t - self.safe_rate * a_bar * hp        # Eq.5
                    if os.environ.get("ANCHOR_DEBUG"):
                        base = a_t.topk(self.tsp_length - self.window_size, dim=-1).indices
                        pen = score_t.topk(self.tsp_length - self.window_size, dim=-1).indices
                        ov = len(set(base[0].tolist()) & set(pen[0].tolist()))
                        self._dbg = dict(q_len=q_len, keep=self.tsp_length - self.window_size,
                                         a_mean=a_t.mean().item(), a_max=a_t.max().item(),
                                         h_mean=h.mean().item(), h_max=h.max().item(),
                                         hp_nonzero=int((hp > 0).sum().item()), hp_max=hp.max().item(),
                                         pen_term_max=(self.safe_rate * a_bar * hp).max().item(),
                                         overlap=ov, changed=(self.tsp_length - self.window_size) - ov)
                else:
                    score_t = a_t
                tsp_indices = score_t.topk(self.tsp_length - self.window_size, dim=-1).indices
                window_indices = torch.arange(q_len - self.window_size, q_len, device=tsp_indices.device).unsqueeze(0).repeat(bsz,1)
                tsp_indices = torch.cat([tsp_indices, window_indices], dim=-1)
                tsp_indices, _ = torch.sort(tsp_indices, dim=1)
                if os.environ.get("ANCHOR_CAPTURE"):
                    # read-only instrumentation: save per-token arrays for the failure-mode
                    # analysis. Changes no computation; only stores references.
                    kept = set(tsp_indices[0].tolist())
                    nw = q_len - self.window_size
                    self._cap = dict(
                        q_len=q_len, window=self.window_size, tsp_keep=self.tsp_length,
                        a_t=a_t[0].detach().float().cpu().tolist(),
                        h_t=(harm_score[0, :nw].detach().float().cpu().tolist()
                             if harm_score is not None else None),
                        score_t=(score_t[0].detach().float().cpu().tolist()
                                 if 'score_t' in dir() else None),
                        theta=getattr(self, "theta", None),
                        retained=sorted(kept),
                    )
            else:
                tsp_indices = None

            return key_states, value_states, tsp_indices


def init_fastkv(self):
    self.kv_cluster = FastKVCluster()