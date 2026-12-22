import numpy as np

_SPECIAL = ("<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>")
_ROLES = ("system", "user", "assistant")


def content_index(tok, ids):
    n = len(ids)
    sp = {tok.convert_tokens_to_ids(t) for t in _SPECIAL}
    role = {tok.convert_tokens_to_ids(t) for t in _ROLES}
    sh = tok.convert_tokens_to_ids("<|start_header_id|>")
    eh = tok.convert_tokens_to_ids("<|end_header_id|>")
    et = tok.convert_tokens_to_ids("<|eot_id|>")
    keep = np.ones(n, bool)
    for i, t in enumerate(ids):
        if t in sp:
            keep[i] = False
        if t in role and i > 0 and ids[i - 1] == sh:
            keep[i] = False
            for j in (i + 1, i + 2):
                if j < n:
                    keep[j] = False
    try:
        s = ids.index(eh); e = ids.index(et)
        if e > s:
            keep[s:e + 1] = False
    except ValueError:
        pass
    return np.where(keep)[0]
