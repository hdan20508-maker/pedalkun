"""Audio in, pedal decision, MIDI out."""
import shutil
import subprocess
import numpy as np
import pretty_midi
import torch
from .common import FPS, FS


def load_audio(path):
    """Any format -> mono 44.1 kHz float32"""
    import soundfile as sf
    import soxr
    try:
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except Exception:                                    # m4a, mp4 and the like
        if not shutil.which("ffmpeg"):
            raise ValueError(f"could not read {path}: install ffmpeg for this format, or convert it to WAV, FLAC or MP3")
        r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(FS), "-"], capture_output=True)
        if r.returncode:
            raise ValueError(f"could not read {path}: {r.stderr.decode()[-300:]}")
        return np.frombuffer(r.stdout, np.float32).copy()
    x = x.mean(1)
    return (soxr.resample(x, sr, FS) if sr != FS else x).astype(np.float32)


def transkun_events(tk, x):
    """Stock Transkun. -> notes, its own sustain pedal, its soft pedal"""
    dev = next(tk.parameters()).device
    with torch.no_grad():
        ev = tk.transcribe(torch.from_numpy(x[:, None]).to(dev))
    pick = lambda p: np.array([(e.start, e.end) for e in ev if e.pitch == p]).reshape(-1, 2)
    notes = np.array(sorted((e.start, e.end, e.pitch, e.velocity) for e in ev if e.pitch > 0), dtype=float).reshape(-1, 4)
    return notes, pick(-64), pick(-67)


def decode(c, bias=0.0, edge=0.5, cost=2.0):
    """Best up/down path through the whole piece (Viterbi). -> [k, 2] seconds"""
    s = np.clip(c["on"], -8, 8) + bias
    up = edge * np.clip(c["press"], -8, 8) - cost        # reward for switching where an event is heard
    dn = edge * np.clip(c["lift"], -8, 8) - cost
    T = len(s)
    back = np.zeros((T, 2), np.int8)
    a, b = 0.0, -1e9
    for t in range(T):
        x, y = float(up[t]), float(dn[t])
        na, back[t, 0] = (b + y, 1) if b + y > a else (a, 0)
        nb, back[t, 1] = (a + x, 0) if a + x > b else (b, 1)
        a, b = na - s[t] / 2, nb + s[t] / 2
    st, path = int(b > a), np.zeros(T, np.int8)
    for t in range(T - 1, -1, -1):
        path[t] = st
        st = back[t, st]
    f = np.flatnonzero(np.diff(np.concatenate([[0], path, [0]])))

    def refine(i, curve):                                # centre of the event bump gives sub-frame timing
        j = np.arange(max(0, i - 2), min(T, i + 3))
        w = 1 / (1 + np.exp(-curve[j])) + 1e-6
        return float(np.clip((j * w).sum() / w.sum(), i - 1, i + 1)) / FPS
    seg = [(refine(p, c["press"]) if p > 0 else 0.0, refine(q, c["lift"]) if q < T else T / FPS) for p, q in f.reshape(-1, 2)]
    out = []
    for p, q in seg:
        if out:
            p = max(p, out[-1][1] + 0.012)
        if q - p > 0.02:
            out.append((p, q))
    return np.array(out).reshape(-1, 2)


def write_midi(path, notes, pedal, soft=()):
    """Keys keep the length they were really held; the sustain is in the pedal (CC64)."""
    pm = pretty_midi.PrettyMIDI(resolution=960)
    inst = pretty_midi.Instrument(0)
    inst.notes = [pretty_midi.Note(int(v), int(p), a, max(b, a + 0.005)) for a, b, p, v in notes]
    inst.control_changes = [pretty_midi.ControlChange(64, 0, 0.0)]
    for a, b in pedal:
        inst.control_changes += [pretty_midi.ControlChange(64, 127, float(a)), pretty_midi.ControlChange(64, 0, float(b))]
    for a, b in soft:
        inst.control_changes += [pretty_midi.ControlChange(67, 127, a), pretty_midi.ControlChange(67, 0, b)]
    inst.control_changes.sort(key=lambda c: c.time)
    pm.instruments.append(inst)
    pm.write(path)
