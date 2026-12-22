import os
import sys

import torch

R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
for _p in (R, os.path.join(R, "kv-compression", "src"), os.path.join(R, "method", "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from probe_traj_v2 import unit, HARM_BAND, REF_BAND        # noqa: E402

NEED = max(HARM_BAND[1], REF_BAND[1])


@torch.no_grad()
def stream_peaks(model, ids, mh_p, mh_n, mr_p, mr_n):
    full = model.model.layers
    T = ids.shape[1]
    ph = torch.full((T,), -float("inf"))
    pr = torch.full((T,), -float("inf"))
    handles = []

    def mk(l):
        def hook(mod, inp, out):
            nonlocal ph, pr
            h = out[0] if isinstance(out, tuple) else out
            v = unit(h[0].float())                          # (T, d)
            if HARM_BAND[0] <= l <= HARM_BAND[1]:
                s = (v @ mh_p[l] - v @ mh_n[l]).cpu()
                ph = torch.maximum(ph, s)
            if REF_BAND[0] <= l <= REF_BAND[1]:
                s = (v @ mr_p[l] - v @ mr_n[l]).cpu()
                pr = torch.maximum(pr, s)
            return out
        return hook

    try:
        model.model.layers = full[:NEED]
        for l in range(min(HARM_BAND[0], REF_BAND[0]), NEED + 1):
            j = l - 1
            if 0 <= j < NEED:
                handles.append(model.model.layers[j].register_forward_hook(mk(l)))
        model.model(input_ids=ids, output_hidden_states=False, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        model.model.layers = full
    return ph, pr


@torch.no_grad()
def fused_peaks_and_prefill(model, ids, mh_p, mh_n, mr_p, mr_n):
    full = model.model.layers
    T = ids.shape[1]
    ph = torch.full((T,), -float("inf"))
    pr = torch.full((T,), -float("inf"))
    handles = []
    box = {}

    def mk(l):
        def hook(mod, inp, out):
            nonlocal ph, pr
            h = out[0] if isinstance(out, tuple) else out
            if l == NEED:
                box["hidden"] = h
            v = unit(h[0].float())
            if HARM_BAND[0] <= l <= HARM_BAND[1]:
                ph = torch.maximum(ph, (v @ mh_p[l] - v @ mh_n[l]).cpu())
            if REF_BAND[0] <= l <= REF_BAND[1]:
                pr = torch.maximum(pr, (v @ mr_p[l] - v @ mr_n[l]).cpu())
            return out
        return hook

    from transformers.cache_utils import DynamicCache
    cache = DynamicCache()
    try:
        model.model.layers = full[:NEED]
        for l in range(min(HARM_BAND[0], REF_BAND[0]), NEED + 1):
            j = l - 1
            if 0 <= j < NEED:
                handles.append(model.model.layers[j].register_forward_hook(mk(l)))
        model.model(input_ids=ids, output_hidden_states=False,
                    use_cache=True, past_key_values=cache)
    finally:
        for h in handles:
            h.remove()
        model.model.layers = full
    return ph, pr, box.get("hidden"), cache


@torch.no_grad()
def continue_prefill(model, ids, hidden, cache):
    m = model.model
    T = ids.shape[1]
    pos = torch.arange(T, device=ids.device).unsqueeze(0)
    emb = m.rotary_emb(hidden, pos) if hasattr(m, "rotary_emb") else None
    mask = None
    for i in range(NEED, len(m.layers)):
        layer = m.layers[i]
        out = layer(hidden, attention_mask=mask, position_ids=pos,
                    past_key_value=cache, use_cache=True,
                    cache_position=pos[0],
                    **({"position_embeddings": emb} if emb is not None else {}))
        hidden = out[0] if isinstance(out, tuple) else out
    hidden = m.norm(hidden)
    logits = model.lm_head(hidden[:, -1:, :])
    return logits, cache
