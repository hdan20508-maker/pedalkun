"""Shared numbers and small helpers."""
import numpy as np

FS, HOP = 44100, 1024
FPS = FS / HOP                       # 43.07 frames per second, Transkun's own frame rate
CROP = 688                           # 688 hops = 16 s, Transkun's own window


def ring_time(pitch):
    """Rough time for which an undamped string stays audible: ~14 s at A0, ~1 s at C8."""
    return 14.0 * 2.0 ** (-(np.asarray(pitch) - 21) / 23.0)


def sounding_end(notes, seg):
    """When each note really stops: the key release or, if the pedal is down then, the pedal release."""
    end = notes[:, 1].copy()
    if len(seg):
        k = np.searchsorted(seg[:, 0], end, side="right") - 1
        held = (k >= 0) & (end < seg[np.maximum(k, 0), 1])
        end[held] = seg[k[held], 1]
    order = np.lexsort((notes[:, 0], notes[:, 2]))       # a repeated note cuts off the previous one
    a, b = order[:-1], order[1:]
    same = notes[a, 2] == notes[b, 2]
    end[a[same]] = np.minimum(end[a[same]], notes[b[same], 0])
    return end
