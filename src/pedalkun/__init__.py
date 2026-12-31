"""Piano recordings to MIDI: Transkun v2's notes with a better sustain pedal."""
from importlib.resources import files
import torch
from .hold import catch_notes
from .midi import decode, load_audio, transkun_events, write_midi
from .model import load_transkun
from .strings import Strings, predict

__version__ = "1.0.0"
WEIGHTS = files(__package__) / "weights" / "pedalkun.pt"


def best_device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class PedalKun:
    """pk = PedalKun(); pk.transcribe("song.mp3", "song.mid")"""

    def __init__(self, device=None, weights=None):
        self.device = device or best_device()
        ck = torch.load(str(weights or WEIGHTS), map_location="cpu", weights_only=True)
        self.transkun = load_transkun(self.device)
        self.net = Strings(self.transkun).to(self.device)
        self.net.load_state_dict(ck["model"])
        self.net.eval()
        self.settings = ck["decode"]

    def transcribe(self, audio, out=None):
        """audio: a file, or mono 44.1 kHz float32 samples. Writes `out` if given.

        -> dict(notes=[n, 4] start, end, pitch, velocity; pedal=[k, 2] and soft=[k, 2] down, up; all times in seconds)
        """
        x = load_audio(str(audio)) if not hasattr(audio, "shape") else audio
        notes, _, soft = transkun_events(self.transkun, x)
        pedal = decode(predict(self.net, x, notes), **self.settings)
        notes, _ = catch_notes(x, notes, pedal)
        if out:
            write_midi(str(out), notes, pedal, soft)
        return dict(notes=notes, pedal=pedal, soft=soft)
