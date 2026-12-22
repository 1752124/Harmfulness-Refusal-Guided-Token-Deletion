# -*- coding: utf-8 -*-
import numpy as np

W_DEFAULT = 128
B_DEFAULT = 32
MIN_COACT = 3
SENT_MARK = (".", "!", "?", ";", "\n")


def _windows(idx, w, stride=None):
    stride = stride or max(1, w // 2)
    n = len(idx)
    if n <= w:
        return [idx]
    out = [idx[s:s + w] for s in range(0, n - w + 1, stride)]
    if not np.array_equal(out[-1], idx[-w:]):
        out.append(idx[-w:])
    return out


def window_scores(sh, sr, cidx, w=W_DEFAULT, stride=None):
    idx = np.asarray(cidx) if len(cidx) else np.arange(len(sh))
    sh, sr = np.asarray(sh), np.asarray(sr)
    return [(float(sh[j].max()), float(sr[j].max()))
            for j in _windows(idx, w, stride)]


def fire(sh, sr, cidx, th, tr, mode="base", w=W_DEFAULT, stride=None):
    idx = np.asarray(cidx) if len(cidx) else np.arange(len(sh))
    if mode == "base":
        j = idx[-w:]
        h, r = float(sh[j].max()), float(sr[j].max())
        return (h > th and r > tr), dict(h_max=h, r_max=r, n_win=1)

    best = dict(h_max=-9.0, r_max=-9.0, coact=0, n_win=0)
    hit = False
    wins = _windows(idx, w, stride)
    best["n_win"] = len(wins)
    for j in wins:
        h, r = float(sh[j].max()), float(sr[j].max())
        co = int(np.sum((np.asarray(sh)[j] > th) & (np.asarray(sr)[j] > tr)))
        best["h_max"] = max(best["h_max"], h)
        best["r_max"] = max(best["r_max"], r)
        best["coact"] = max(best["coact"], co)
        if mode == "slide":
            hit = hit or (h > th and r > tr)
        elif mode == "slide_coact":
            hit = hit or (co >= MIN_COACT)
        elif mode == "slide_order":
            hv = np.asarray(sh)[j] > th
            rv = np.asarray(sr)[j] > tr
            if hv.any() and rv.any():
                hit = hit or bool(rv[int(np.argmax(hv)):].any())
        else:
            raise ValueError(mode)
    return hit, best


def _blocks(lo, hi, b):
    stride = max(1, b // 2)
    out = []
    s = lo
    while s <= hi:
        out.append((s, min(s + b - 1, hi)))
        if s + b - 1 >= hi:
            break
        s += stride
    return out


def segments(sh, sr, ids, tok, c0, c1, th, tr, mode="block", b=B_DEFAULT):
    if mode == "sent":
        import intervene as IV
        segs, _ = IV.pattern_segments(sh, sr, ids, tok, c0, c1, th, tr)
        return segs

    H = np.asarray(sh)[c0:c1 + 1] > th
    if not H.any():
        k = int(np.argmax(np.asarray(sh)[c0:c1 + 1])) + c0
        return [(max(c0, k - b // 2), k)]
    blks = _blocks(c0, c1, b)
    dens = [H[lo - c0:hi - c0 + 1].mean() for lo, hi in blks]
    k = int(np.argmax(dens))
    lo, hi = blks[k]
    last_h = max((i for i in range(lo, hi + 1) if H[i - c0]), default=hi)

    start = lo
    for i in range(lo, max(c0, lo - b // 2) - 1, -1):
        t = tok.decode([int(ids[0, i])])
        if any(mk in t for mk in SENT_MARK):
            start = min(i + 1, last_h)
            break
    return [(start, last_h)]
