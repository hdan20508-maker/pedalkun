"""The pedal model that follows each string: which keys are down, and how the strings of released keys fade.

A released key whose string keeps ringing means the pedal is down; one that dies at once means it is up. The model gets
Transkun's notes and, for every key, the sound at its own pitch.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from . import common as D
from .model import PedalKun

NEAR = (-24, -19, -12, -1, 1, 12, 19, 24)                 # keys whose sound lands on the same frequencies
CH = 8


def roll(notes, n):
    """What the hands do, per frame and key: down, still able to ring, loudness, time since press and since release,
    and whether another held key could explain the sound. [n, 88, 8]"""
    r = np.zeros((n, 88, CH), np.float32)
    since = np.arange(n + 1, dtype=np.float32) / D.FPS
    for b, e, p, v in notes:                               # in order of onset, so a repeated key overwrites
        q = int(p) - 21
        i, j = int(round(b * D.FPS)), int(round(e * D.FPS))
        j = max(j, i + 1)
        m = min(j + int(D.ring_time(p) * D.FPS), n)
        lo = max(i, 0)
        if lo >= m:
            continue
        t = since[lo - i:m - i] if m - i <= n + 1 else (np.arange(lo - i, m - i) / D.FPS).astype(np.float32)
        r[lo:m, q] = 0
        r[lo:min(j, m), q, 0] = 1
        r[lo:m, q, 1] = 1
        r[lo:m, q, 2] = v / 127
        r[lo:m, q, 3] = np.exp(-t / 0.3); r[lo:m, q, 4] = np.exp(-t / 2.5)
        k = max(j, 0)
        if k < m:
            u = (np.arange(k - j, m - j) / D.FPS).astype(np.float32)
            r[k:m, q, 5] = np.exp(-u / 0.15); r[k:m, q, 6] = np.exp(-u / 1.0)
    for d in NEAR:
        a, b = max(d, 0), 88 + min(d, 0)
        r[:, a - d:b - d, 7] = np.maximum(r[:, a - d:b - d, 7], r[:, a:b, 0])
    return r


class Strings(PedalKun):
    def __init__(self, stock, size=48, asks=4):
        super().__init__(stock)
        f = np.fft.rfftfreq(8192, 1 / D.FS)
        w = np.zeros((88, 4, len(f)), np.float32)
        for p in range(88):
            for h in range(4):
                g = 440 * 2 ** ((p + 21 - 69) / 12) * (h + 1)
                if g < 12000:
                    w[p, h] = np.maximum(1 - np.abs(f - g) / 9.0, 0)
        cut = int((f < 12000).sum())
        self.register_buffer("comb", torch.from_numpy(w[..., :cut]), persistent=False)
        self.register_buffer("window", torch.hann_window(8192), persistent=False)
        self.key_emb = nn.Parameter(torch.randn(88, 8) * 0.1)
        self.enter = nn.Linear(4 + 8 + CH + 8, size)
        self.along = nn.ModuleList(nn.Conv1d(size, size, 5, padding=2 * d, dilation=d) for d in (1, 2, 4))
        self.norms = nn.ModuleList(nn.GroupNorm(4, size) for _ in range(3))
        self.ask = nn.Linear(size, asks)
        self.leave = nn.Sequential(nn.Linear(asks * size + 2, 128), nn.GELU())
        old = self.mix[0]                                  # widen the mixer; new inputs start silent
        self.mix[0] = nn.Linear(old.in_features + 128, old.out_features)
        with torch.no_grad():
            self.mix[0].weight.zero_(); self.mix[0].weight[:, :old.in_features] = old.weight; self.mix[0].bias.copy_(old.bias)

    def follow(self, x, r):
        """[B, T, 128]: what the strings say about the pedal"""
        with torch.no_grad(), torch.autocast(x.device.type, enabled=False):
            s = torch.stft(x.float(), 8192, D.HOP, window=self.window, return_complex=True).abs()[:, :self.comb.shape[-1]].pow(2)
            e = torch.einsum("phf,bft->btph", self.comb, s)[:, :r.shape[1]]
            e = torch.log(e + 1e-7)
            e = (e - e.mean((1, 2, 3), keepdim=True)) / 4
            d = lambda k: F.pad(e.permute(0, 2, 3, 1).flatten(0, 1), (k, 0), mode="replicate")[..., :-k].unflatten(0, (e.shape[0], 88)).permute(0, 3, 1, 2)
            feats = torch.cat([e, (e - d(3)) * 2, e - d(10), r], -1)
        h = self.enter(torch.cat([feats, self.key_emb.expand(*feats.shape[:2], -1, -1)], -1))
        B, T = h.shape[:2]
        h = h.permute(0, 2, 3, 1).flatten(0, 1)            # every key goes through the same small network
        for c, n in zip(self.along, self.norms):
            h = h + F.gelu(n(c(h)))
        h = h.unflatten(0, (B, 88)).permute(0, 3, 1, 2)    # [B, T, 88, size]
        alive = r[..., 1]
        q = self.ask(h).float() + (alive[..., None] - 1) * 12   # only strings that could be sounding
        z = torch.einsum("btpq,btpd->btqd", q.softmax(2).to(h.dtype), h).flatten(2)
        free = (alive * (1 - r[..., 0])).sum(-1)
        return self.leave(torch.cat([z, torch.log1p(free)[..., None], torch.log1p(r[..., 0].sum(-1))[..., None]], -1))

    def forward(self, x, r):
        extra = self.follow(x, r)
        mix, first = self.mix, self.mix[0]
        self.__dict__["_extra"] = extra
        hook = first.register_forward_pre_hook(lambda m, a: (torch.cat([a[0], extra.to(a[0].dtype)], -1),))
        try:
            return super().forward(x)
        finally:
            hook.remove(); self.__dict__.pop("_extra", None)


@torch.no_grad()
def predict(model, x, notes, batch=None):
    """Curves for a whole recording; windows overlap by half and are averaged before anything is decided."""
    dev = next(model.parameters()).device
    model.eval()
    batch = batch or (2 if dev.type != "cuda" else 8)
    n, step, C = len(x) // D.HOP + 1, D.CROP // 2, D.CROP
    x = np.concatenate([np.zeros(step * D.HOP, np.float32), x, np.zeros((C + step) * D.HOP, np.float32)])
    acc, tot = {}, np.zeros(n + 2 * C + step + 2, np.float32)
    win = np.minimum(np.arange(C + 1) + 1, np.arange(C + 1)[::-1] + 1).astype(np.float32)
    starts = list(range(0, n + step, step))
    for i in range(0, len(starts), batch):
        s = starts[i:i + batch]
        b = torch.from_numpy(np.stack([x[a * D.HOP:(a + C) * D.HOP] for a in s])).to(dev)
        rs = []
        for a in s:
            t = (a - step) / D.FPS
            m = notes[(notes[:, 0] > t - 14) & (notes[:, 0] < t + C / D.FPS + 0.1)].copy()
            m[:, :2] -= t
            rs.append(roll(m, C + 1))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda" and torch.cuda.is_bf16_supported()):
            o = model(b, torch.from_numpy(np.stack(rs)).to(dev))
        for k in ("depth", "on", "press", "lift"):
            v = o[k].float().cpu().numpy()
            if k not in acc:
                acc[k] = np.zeros(len(tot), np.float32)
            for j, a in enumerate(s):
                acc[k][a:a + C + 1] += v[j] * win
        for a in s:
            tot[a:a + C + 1] += win
    return {k: (v / np.maximum(tot, 1e-6))[step:step + n] for k, v in acc.items()}
