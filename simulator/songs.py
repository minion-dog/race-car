"""Three race tracks of our own, made by this program: drums, a bass and a melody from random numbers. Nobody else's music is in here, and none is imitated.

    make(folder)     writes the files that are missing (about a second each)"""
import wave
from pathlib import Path

import numpy as np

RATE = 32000
#        name             beats a minute, lowest note (MIDI), the chords (steps above it), the scale, seed
TRACKS = (("Full Throttle", 152, 33, (0, 8, 3, 10), (0, 3, 5, 7, 10), 11),
          ("Last Lap", 160, 36, (0, 5, 8, 7), (0, 2, 3, 7, 8), 23),
          ("Pit Lane", 128, 31, (0, 3, 5, 10), (0, 3, 5, 7, 10), 35))


def tone(note, s, bright):
    """A note with overtones that never get above what the file can hold"""
    f, t = 440 * 2 ** ((note - 69) / 12), np.arange(int(s * RATE)) / RATE
    k = np.arange(1, min(int(RATE * 0.45 / f), bright) + 1)
    return (np.sin(2 * np.pi * f * np.outer(k, t)) / k[:, None]).sum(0) * np.minimum(1, t / 0.004) * np.minimum(1, (s - t) / 0.012)


def song(beat, low, chords, scale, seed):
    """Sixteen bars that go on at their end where they began"""
    rng, step = np.random.default_rng(seed), 60 / beat / 4          # a sixteenth
    out, noise = np.zeros(int(round(256 * step * RATE))), rng.normal(0, 1, RATE)

    def add(at, x, loud):
        i = (int(round(at * step * RATE)) + np.arange(len(x))) % len(out)      # what rings over the end belongs to the beginning
        out[i] += loud * x

    t = np.arange(int(0.22 * RATE)) / RATE
    kick = np.sin(2 * np.pi * (48 * t + 5.2 * (1 - np.exp(-t * 32)))) * np.exp(-t * 13)
    snare = (noise[:len(t)] * 0.6 + np.sin(2 * np.pi * 190 * t) * 0.6) * np.exp(-t * 21)
    hat = np.diff(noise[:int(0.05 * RATE) + 1]) * np.exp(-np.arange(int(0.05 * RATE)) / RATE * 90)
    tune = [(int(rng.choice(scale)) + 12 * int(rng.integers(0, 2))) if rng.random() < 0.72 else None for _ in range(32)]      # two bars of melody
    for bar in range(16):
        root = low + chords[bar // 2 % 4]
        for i in range(16):
            at = 16 * bar + i
            if i % 4 == 0 and not (bar == 7 and i > 8):
                add(at, kick, 0.95)
            if i % 8 == 4 or bar % 8 == 7 and i >= 12:
                add(at, snare, 0.42)
            add(at, hat, 0.10 if i % 4 == 2 else 0.045)
            if i % 4:                                               # between the beats of the drum
                add(at, tone(root + (12 if i % 4 == 2 else 0), 0.9 * step, 9), 0.21)
            note = tune[(bar % 2) * 16 + i] if 4 <= bar < 8 or bar >= 12 else tune[i % 8] if i % 2 == 0 and bar >= 2 else None
            if note is not None:
                x = tone(root + 36 + note, 1.6 * step, 6)
                add(at, x, 0.085)
                add(at + 3, x, 0.03)                                # an echo
    out = np.tanh(1.1 * out / np.abs(out).max() * 1.4)
    return out * 0.8 / np.abs(out).max()


def make(folder):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    for name, *what in TRACKS:
        file = folder / (name + ".wav")
        if not file.exists():
            x, new = (song(*what) * 32767).astype("<i2"), folder / (name + ".new")
            with wave.open(str(new), "wb") as f:
                f.setparams((1, 2, RATE, 0, "NONE", ""))
                f.writeframes(x.tobytes())
            new.replace(file)