"""Timed syllables + loudness -> per-frame ARKit shape key values."""
import numpy as np

NAMES = ["jawOpen", "mouthFunnel", "mouthPucker", "mouthStretch_L", "mouthStretch_R",
         "mouthPress_L", "mouthPress_R"]


def _shape(jaw=0.0, funnel=0.0, pucker=0.0, stretch=0.0, press=0.0):
    return np.array([jaw, funnel, pucker, stretch, stretch, press, press])


SHAPES = {
    "a": _shape(jaw=.55), "i": _shape(jaw=.2, stretch=.55), "e": _shape(jaw=.32, stretch=.4),
    "ae": _shape(jaw=.45, stretch=.4), "u": _shape(jaw=.22, funnel=.4, pucker=.9),
    "o": _shape(jaw=.32, funnel=.7, pucker=.45), "aw": _shape(jaw=.45, funnel=.75, pucker=.2),
    "ue": _shape(jaw=.18, stretch=.35), "oe": _shape(jaw=.35),
}
W = _shape(jaw=.2, funnel=.35, pucker=.75)
CLOSED = _shape(press=.7)
GLIDE = {"j": SHAPES["i"], "w": SHAPES["u"], "a": SHAPES["a"]}


def frames(syllables: list[dict], audio: np.ndarray, rate: int, fps: int, count: int) -> np.ndarray:
    rms = np.array([np.sqrt(np.mean(c**2) + 1e-12) if len(c := audio[int(i * rate / fps):int((i + 1) * rate / fps)])
                    else 0.0 for i in range(count)])
    loud = np.clip(rms / np.percentile(rms[rms > 0], 90), 0, 1)
    out = np.zeros((count, len(NAMES)))
    for i in range(count):
        t = (i + 0.5) / fps
        for s in syllables:
            if not s["start"] <= t < s["end"]:
                continue
            r = (t - s["start"]) / (s["end"] - s["start"])
            pose = SHAPES[s["v"]]
            if s["onset_w"] and r < .4:
                pose = W
            if s["glide"] and r > .6:
                pose = GLIDE[s["glide"]]
            out[i] = pose
            out[i, 0] *= 0.6 + 0.4 * loud[i]
            if (s["onset_lips"] and r < .3) or (s["close"] and r > .6):
                out[i] = CLOSED
    for i in range(1, count):
        out[i] = 0.7 * out[i] + 0.3 * out[i - 1]
    return out
