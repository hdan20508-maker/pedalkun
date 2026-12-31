"""A chord struck while the pedal is up often gets an end a few hundredths of a second before the pedal comes down,
so the pedal misses it and it plays back dry (Transkun issue #23). Those keys are held until the pedal catches them.
"""
import numpy as np
from .common import FS


def _freq(p):
    return 440 * 2 ** ((p - 69) / 12)


def _power(x, t, freqs, size, pad):
    """Energy at the given frequencies in a window centred on t seconds."""
    i = int(t * FS) - size // 2
    if i < 0 or i + size > len(x):
        return None
    s = np.abs(np.fft.rfft(x[i:i + size] * np.hanning(size), pad * size)) ** 2
    k = np.round(np.asarray(freqs) / FS * pad * size).astype(int)
    k = k[k < len(s) - 6]
    r = 2 if pad == 2 else 5
    return sum(s[a - r:a + r + 1].sum() for a in k)


def _next_strike(notes):
    nxt, last = np.full(len(notes), np.inf), {}
    for i in np.argsort(-notes[:, 0], kind="stable"):
        nxt[i] = last.get(notes[i, 2], np.inf)
        last[notes[i, 2]] = notes[i, 0]
    return nxt


def catch_notes(x, notes, seg, reach=0.10, max_drop=8.0):
    """Notes struck since the last lift that end up to `reach` seconds before a press are held until the press,
    if together they are still heard 150 ms after it (fallen by less than max_drop dB)."""
    out, nxt, count = notes.copy(), _next_strike(notes), 0
    for j, (press, _) in enumerate(seg):
        lift = seg[j - 1, 1] if j else -1
        end = notes[:, 1]
        idx = np.flatnonzero((end <= press) & (end > press - reach) & (end > lift) & (nxt > press + 0.02) & (notes[:, 0] >= lift - 0.06))
        before = after = 0.0
        for i in idx:
            f = _freq(notes[i, 2]) * np.array([1, 2, 3])
            a = _power(x, max(end[i] - 0.03, notes[i, 0] + 0.03), f, 4096, 2)
            b = _power(x, press + 0.15, f, 4096, 2)
            if a is not None and b is not None:
                before += a; after += b
        if before > 0 and 10 * np.log10((after + 1e-9) / (before + 1e-9)) > -max_drop:
            out[idx, 1] = press + 0.015
            count += len(idx)
    return out, count
