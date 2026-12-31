"""pedalkun song.mp3 [more files] [-o out.mid]"""
import argparse
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(prog="pedalkun", description="Piano recording to MIDI, with the sustain pedal (CC64).")
    p.add_argument("audio", nargs="+", type=Path, help="recordings (WAV, FLAC, MP3; other formats need ffmpeg)")
    p.add_argument("-o", "--out", type=Path, help="output file, or a folder for several recordings (default: next to each recording)")
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), help="default: the fastest available")
    a = p.parse_args()
    folder = a.out if a.out and (a.out.is_dir() or len(a.audio) > 1) else None
    missing = [str(f) for f in a.audio if not f.is_file()]
    if missing:
        p.error("not found: " + ", ".join(missing))
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    from . import PedalKun
    pk, failed = PedalKun(a.device), False
    for f in a.audio:
        out = folder / (f.stem + ".mid") if folder else a.out or f.with_suffix(".mid")
        try:
            r = pk.transcribe(f, out)
        except ValueError as e:
            print(e, file=sys.stderr)
            failed = True
            continue
        print(f"{out}: {len(r['notes'])} notes, {len(r['pedal'])} pedal presses")
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
