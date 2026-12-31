# PedalKun

Piano recordings to MIDI, with a sustain pedal that cuts fewer notes short.

The notes come from [Transkun v2](https://github.com/Yujia-Yan/Transkun), unchanged. PedalKun replaces its sustain pedal with a model trained only for that job, which follows how the strings of released keys keep ringing. The trained model (20 MB) is included.

[Open in Colab](https://colab.research.google.com/github/hdan20508-maker/pedalkun/blob/main/PedalKun.ipynb)

While this repository is private, Colab needs access too: tick "Include private repos" when it asks to connect to GitHub, and add a [GitHub token](https://github.com/settings/personal-access-tokens) that can read this repository as a Colab secret named `GITHUB_TOKEN`.

## Install

Python 3.9 or newer.

```bash
gh auth setup-git
pip install git+https://github.com/hdan20508-maker/pedalkun
```

The first line is needed only while this repository is private: it lets pip use your [GitHub CLI](https://cli.github.com) login.

WAV, FLAC and MP3 work as they are. Other formats, such as M4A, need [ffmpeg](https://ffmpeg.org).

## Use

```bash
pedalkun song.mp3
```

This writes `song.mid` next to the recording. It uses an NVIDIA GPU or Apple silicon if there is one, otherwise the CPU.

```bash
pedalkun song.mp3 -o result.mid
pedalkun *.mp3 -o midi/
pedalkun song.mp3 --device cpu
```

From Python:

```python
from pedalkun import PedalKun

pk = PedalKun()
result = pk.transcribe("song.mp3", "song.mid")
result["notes"]   # start, end, pitch, velocity
result["pedal"]   # down, up
```

**Play the MIDI in something that supports the sustain pedal (CC64).** Keys are written at about the length they were really held, so the piano roll stays readable, and the pedal does the sustaining. Without pedal support the notes sound short.

## Results

A note counts as cut short if it stops sounding more than 0.3 s early, and as too long if it stops more than 0.3 s late. Lower is better.

| Test set | Model | Cut short | Too long |
|---|---|---|---|
| 38 real recordings (Saarland Music Data) | Transkun v2 | 8.37% | **0.67%** |
| | PedalKun | **4.19%** | 2.20% |
| 14 MAESTRO recordings | Transkun v2 | 3.02% | **1.47%** |
| | PedalKun | **1.29%** | 1.99% |
| The same 14 with added echo | Transkun v2 | 3.98% | **3.93%** |
| | PedalKun | **1.69%** | 4.51% |

Up to the first two minutes of each recording were scored. None of them were used for training or for choosing settings.

## Limits

- Fewer notes are cut short, but slightly more ring too long, mostly in echoey rooms.
- Missed or extra notes are Transkun's, and are not changed here.
- The pedal is written as fully down or fully up. There is no half-pedalling.
- Solo piano only.

## How it works

1. Transkun v2 finds the notes and the soft pedal.
2. The pedal model reads the recording and those notes. For every key it measures the sound at that key's own pitch. If a released key's string keeps ringing, the pedal is down.
3. Overlapping 16-second windows are averaged, then one decision is made over the whole piece, so a pedal press can last any length of time.
4. If a chord was let go just before the pedal came down and is still heard afterwards, its keys are held up to 0.12 s longer so the pedal catches them ([Transkun issue #23](https://github.com/Yujia-Yan/Transkun/issues/23)).

This repository contains the transcriber only, not the training code.

## Licence and credits

The code is under the [MIT licence](LICENSE). **The trained model is for non-commercial use only** ([CC BY-NC-SA 4.0](LICENSE-WEIGHTS.md)), because the MAESTRO recordings it was trained on have that licence.

- [Transkun](https://github.com/Yujia-Yan/Transkun) by Yujia Yan and Zhiyao Duan (MIT). The pedal model starts from its last layers.
- [MAESTRO v3](https://magenta.tensorflow.org/datasets/maestro) (CC BY-NC-SA 4.0): training.
- [MIT Acoustical Reverberation Scene Statistics Survey](https://mcdermottlab.mit.edu/Reverb/IR_Survey.html) and [Detmold room responses](https://zenodo.org/records/4116247) (CC BY 4.0): echoes added in training.
- [Saarland Music Data](https://zenodo.org/records/24585449) (CC BY-NC-SA 3.0): testing only.
