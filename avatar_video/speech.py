"""Thai text + speech audio -> timed syllables (vowel shape, onset, coda)."""
import os
import re
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))
os.environ.setdefault("PYTHAINLP_DATA", str(ROOT / "models" / "pythainlp"))
ALIGN_MODEL = "airesearch/wav2vec2-large-xlsr-53-th"
TONES = "˥˦˧˨˩"


def words_of(text: str) -> list[str]:
    from pythainlp.tokenize import word_tokenize
    from pythainlp.util import maiyamok, num_to_thaiword

    if re.search(r"[A-Za-z]", text):
        raise SystemExit("English letters are not supported: write them the way they are read, in Thai.")
    text = re.sub(r"\d+", lambda m: num_to_thaiword(int(m.group())), text)
    words = maiyamok(word_tokenize(text, keep_whitespace=False))
    return [w for w in words if re.search(r"[ก-๙]", w)]


def vowel_shape(vowel: str) -> str:
    """IPA vowel nucleus -> mouth shape name."""
    for prefix, shape in (("aː", "a"), ("a", "a"), ("iː", "i"), ("i", "i"), ("eː", "e"), ("e", "e"),
                          ("ɛ", "ae"), ("uː", "u"), ("u", "u"), ("oː", "o"), ("o", "o"), ("ɔ", "aw"),
                          ("ɯ", "ue"), ("ɤ", "oe")):
        if vowel.startswith(prefix):
            return shape
    return "a"


def phonemes(word: str) -> list[dict]:
    """One dict per spoken syllable of a word."""
    from pythainlp.transliterate import transliterate

    ipa = transliterate(word, engine="thaig2p")
    out = []
    for chunk in ipa.split("."):
        syl = "".join(c for c in chunk if c not in TONES and c not in " ̚͡")
        if not syl:
            continue
        m = re.search(r"[aiueoɛɔɯɤ]ː?", syl)
        if not m:
            continue
        onset, nucleus, rest = syl[:m.start()], m.group(), syl[m.end():]
        glide = ""
        if rest[:1] in ("j", "w"):
            glide = rest[0]
        elif rest[:1] in ("a", "ə"):  # centering diphthongs ia, ɯa, ua
            glide = "a"
        out.append({
            "ipa": syl,
            "v": vowel_shape(nucleus),
            "glide": glide,
            "onset_lips": onset[:1] in ("b", "p", "m"),
            "onset_w": onset.endswith("w"),
            "close": rest.endswith(("p", "m")),
        })
    return out


def align(text: str, wav_path: str) -> list[dict]:
    """Force-align the words to the audio, then split each word among its syllables."""
    import torch
    import torchaudio
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    proc = Wav2Vec2Processor.from_pretrained(ALIGN_MODEL)
    model = Wav2Vec2ForCTC.from_pretrained(ALIGN_MODEL).eval()
    with wave.open(wav_path) as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    with torch.no_grad():
        values = proc(audio, sampling_rate=16000, return_tensors="pt").input_values
        logp = torch.log_softmax(model(values).logits, -1)
    vocab = proc.tokenizer.get_vocab()
    words = words_of(text)
    chars = [[c for c in w if c in vocab] for w in words]
    target = torch.tensor([[vocab[c] for w in chars for c in w]])
    blank = proc.tokenizer.pad_token_id
    path, score = torchaudio.functional.forced_align(logp, target, blank=blank)
    spans = torchaudio.functional.merge_tokens(path[0], score[0].exp(), blank=blank)
    sec = len(audio) / 16000 / logp.shape[1]

    out, i = [], 0
    for word, cs in zip(words, chars):
        group = spans[i:i + len(cs)]
        i += len(cs)
        sylls = phonemes(word)
        if not group or not sylls:
            continue
        start, end = group[0].start * sec, group[-1].end * sec
        step = (end - start) / len(sylls)
        conf = float(np.mean([t.score for t in group]))
        for k, s in enumerate(sylls):
            out.append({**s, "word": word, "start": start + k * step, "end": start + (k + 1) * step, "score": conf})
    # hold each syllable until the next begins, but not across a pause
    for a, b in zip(out, out[1:]):
        a["end"] = b["start"] if b["start"] - a["end"] < 0.25 else a["end"] + 0.08
    return out
