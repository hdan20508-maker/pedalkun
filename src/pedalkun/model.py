"""PedalKun: Transkun v2 with a pedal branch of its own."""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

# Newer PyTorch releases dropped torch.jit.script, which Transkun uses only as a speed-up.
if not hasattr(torch.jit, "script"):
    torch.jit.script = lambda f=None, *a, **k: f if f is not None else (lambda g: g)

BINS = 33


def load_transkun(device="cpu"):
    from importlib.resources import files
    import moduleconf
    import transkun.ModelTransformer  # noqa: F401
    p = files("transkun") / "pretrained"
    m = moduleconf.parseFromFile(str(p / "2.0.conf"))["Model"]
    net = m.module.TransKun(conf=m.config)
    ck = torch.load(str(p / "2.0.pt"), map_location="cpu", weights_only=False)
    net.load_state_dict(ck.get("best_state_dict", ck.get("state_dict")))
    return net.to(device).eval().requires_grad_(False)


def frames_of(x):
    """[B, samples] -> [B, 1, T, 4096], the framing Transkun was trained with."""
    from transkun.Util import makeFrame
    return makeFrame(x[:, None], 1024, 4096)


class Local(nn.Module):
    """Full frame-rate view of the spectrum and of how fast each band is dying away.

    Transkun's encoder works on 186 ms tokens; most pedal lifts are shorter than that.
    """
    def __init__(self, out):
        super().__init__()
        c = 32
        def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.GELU(),
                                              nn.Conv2d(o, o, 3, stride=(1, 2), padding=1), nn.GroupNorm(4, o), nn.GELU())
        self.conv = nn.Sequential(block(5, c), block(c, c), block(c, 2 * c))
        self.out = nn.Linear(2 * c * 29, out)

    def forward(self, mel):                              # [B, T, 229, 6]
        s, sharp = mel[..., 0], mel[..., 1:].mean(-1)
        d = lambda k: F.pad(s, (0, 0, k, 0), mode="replicate")[:, :-k]
        h = torch.stack([s, sharp, (s - d(1)) * 4, (s - d(3)) * 2, s - d(8)], 1)
        return self.out(self.conv(h).permute(0, 2, 1, 3).flatten(2))


class PedalKun(nn.Module):
    def __init__(self, transkun, fork=2, width=256, note_width=48):
        super().__init__()
        self._trunk = [transkun]                         # in a list: frozen, not saved in our checkpoint
        bb, d = transkun.backbone, transkun.conf.baseSize * 4
        self.fork = fork
        self.layers = nn.ModuleList(copy.deepcopy(l) for l in bb.encoderLayers[-fork:]).requires_grad_(True)
        self.up = copy.deepcopy(bb.upConv1dSkip).requires_grad_(True)     # starts as Transkun's own pedal read-out
        self.note_up = nn.Linear(d, note_width * 8)
        self.note_head = nn.Linear(note_width, 2)        # per pitch: key held? string sounding?
        self.note_query = nn.Linear(note_width + 2, 4)
        self.pitch = nn.Parameter(torch.zeros(88, note_width))
        self.local = Local(160)
        self.mix = nn.Sequential(nn.Linear(self.up.out_channels + 4 * (note_width + 2) + 160, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(0.1))
        self.time = nn.GRU(width, width // 2, 2, batch_first=True, bidirectional=True, dropout=0.1)
        self.head = nn.Sequential(nn.LayerNorm(2 * width), nn.Dropout(0.1), nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, BINS + 3))
        self.register_buffer("centres", torch.linspace(0, 1, BINS))

    @torch.no_grad()
    def trunk(self, x):
        """Everything up to the fork, exactly as in Transkun and never trained."""
        tk = self._trunk[0]
        fr = frames_of(x)
        fr = (fr - fr.mean([1, 2, 3], keepdim=True)) / (fr.std([1, 2, 3], keepdim=True) + 1e-8)
        with torch.autocast(x.device.type, enabled=False):
            mel = tk.framewiseFeatureExtractor(fr.float())[:, 0]
        bb = tk.backbone
        h = mel.permute(0, 3, 1, 2)
        pf = bb.posEmbedBuilder(torch.arange(h.shape[-1], device=x.device).float()).transpose(-1, -2).unsqueeze(-2)
        h = bb.downConv(bb.inputConv(h) + pf).permute(0, 2, 3, 1)
        h = F.pad(h, (0, 0, 1, 0, 1, 0))
        ct, cf = (torch.arange(n, device=x.device).float() for n in (h.shape[1], h.shape[2]))
        tgt = bb.posEmbedBuilderAttnTE(ct, torch.tensor(tk.targetMIDIPitch, device=x.device).float())
        h = torch.cat([h + bb.posEmbedBuilderAttnTF(ct, cf), tgt[None].expand(h.shape[0], -1, -1, -1)], -2)
        for l in bb.encoderLayers[:-self.fork]:
            h = l(h)
        return mel, h

    def forward(self, x):                                # [B, samples]
        mel, h = self.trunk(x)
        T = mel.shape[1]
        for l in self.layers:
            h = l(h)
        h = h[:, 1:, -90:]                               # sustain, soft pedal, 88 keys
        ped = self.up(h[:, :, 0].transpose(1, 2))[..., :T].transpose(1, 2)
        n = self.note_up(h[:, :, 2:]).unflatten(-1, (8, -1)).permute(0, 1, 3, 2, 4).flatten(1, 2)[:, :T] + self.pitch
        notes = self.note_head(n)                        # [B, T, 88, (key, sound)]
        n = torch.cat([n, notes.detach().sigmoid()], -1)
        pooled = torch.einsum("btpq,btpd->btqd", self.note_query(n).softmax(2), n).flatten(2)
        z = self.mix(torch.cat([ped, pooled, self.local(mel)], -1))
        with torch.autocast(x.device.type, enabled=False):  # recurrent layers are not safe in half precision
            z = z.float()
            y = self.head(torch.cat([z, self.time(z)[0]], -1))
        logits = y[..., :BINS]
        return dict(bins=logits, depth=(logits.softmax(-1) * self.centres).sum(-1),
                    on=y[..., BINS], press=y[..., BINS + 1], lift=y[..., BINS + 2],
                    key=notes[..., 0].float(), sound=notes[..., 1].float())
