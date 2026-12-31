import numpy as np
import pretty_midi
from pedalkun import PedalKun
from pedalkun.midi import decode, write_midi


def test_decode_finds_one_press():
    on = np.full(200, -6.0); on[50:120] = 6
    press, lift = np.full(200, -6.0), np.full(200, -6.0)
    press[50] = lift[120] = 6
    seg = decode(dict(on=on, press=press, lift=lift), bias=-0.5, edge=1.0, cost=0.5)
    assert seg.shape == (1, 2)
    assert np.allclose(seg[0] * 44100 / 1024, [50, 120], atol=1)


def test_midi_keeps_notes_and_pedal(tmp_path):
    out = str(tmp_path / "a.mid")
    write_midi(out, np.array([[0.5, 0.8, 60, 90]]), np.array([[0.7, 2.0]]))
    i = pretty_midi.PrettyMIDI(out).instruments[0]
    assert [(n.pitch, n.velocity) for n in i.notes] == [(60, 90)]
    assert [(c.value, round(c.time, 2)) for c in i.control_changes] == [(0, 0.0), (127, 0.7), (0, 2.0)]


def test_transcribes_a_plucked_a4(tmp_path):
    t = np.arange(4 * 44100) / 44100
    x = np.zeros(len(t), np.float32)
    s = t[t >= 1] - 1
    x[t >= 1] = sum(np.sin(2 * np.pi * 440 * h * s) * np.exp(-s * (1 + h)) / h ** 2 for h in range(1, 7)) * 0.2
    r = PedalKun("cpu").transcribe(x, tmp_path / "a.mid")
    assert 69 in r["notes"][:, 2]
    assert abs(r["notes"][r["notes"][:, 2] == 69][0, 0] - 1) < 0.05
