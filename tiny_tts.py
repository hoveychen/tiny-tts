#!/usr/bin/env python3
"""tiny-tts: streaming text-to-speech with ~1.45 MB INT8 ONNX models (English and Mandarin Chinese).

Runtime: onnxruntime + numpy (+ soundfile for writing wav). Text front-end: en_text.py / zh_text_en.py (misaki G2P),
configured exactly as when the training data was phonemized.

    python tiny_tts.py --lang en --text "Hello world." -o hello.wav
    python tiny_tts.py --lang zh --text "你好，欢迎使用。" --speed 0.9 -o nihao.wav

Library use:

    from tiny_tts import TinyTTS
    tts = TinyTTS("en")
    for chunk in tts.stream("Hello world.", speed=1.0):   # float32 mono chunks, 24 kHz
        ...
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 24000
CHUNK = 8       # phonemes committed per step
LOOKAHEAD = 8   # extra phonemes the model may look at (not committed)
MODELS = Path(__file__).resolve().parent / "models"
_FIXED_INPUTS = {"phoneme_chunk", "voice_vec", "commit_len", "speed"}


# ----------------------------------------------------------------------------------------------------------
# Text front-ends (the normalisation + G2P used to build the training data)
# ----------------------------------------------------------------------------------------------------------
def _split(text, pattern, size, limit):
    """split at sentence ends, then pack consecutive sentences up to `limit` (training utterances were that short)"""
    out, cur = [], ""
    for p in (p for p in re.split(pattern, text) if p.strip()):
        if cur and size(cur + p) > limit:
            out.append(cur.strip())
            cur = p
        else:
            cur += p
    return out + [cur.strip()] if cur.strip() else out


class EnglishFrontend:
    """en_text.py: numbers -> words, misaki US G2P, espeak for words missing from its dictionary."""
    def __init__(self):
        import en_text
        self._t = en_text

    def sentences(self, text):
        text = re.sub(r"\s+", " ", text).strip()
        return _split(text, r"(?<=[.!?])(?=\s+[\"'“(]?[A-Z0-9])|(?<=[.!?][\"'”)])(?=\s+[\"'“(]?[A-Z0-9])", lambda s: len(s.split()), 40)

    def phonemize(self, sentence):
        return self._t.phonemize(sentence)


class ChineseFrontend:
    """zh_text_en.py: numbers -> spoken Chinese, misaki ZHG2P 1.1, English words / acronyms inside Chinese text."""
    _HAN = re.compile(r"[\u4e00-\u9fff]")

    def __init__(self):
        import opencc
        import zh_text_en
        self._cc = opencc.OpenCC("t2s")
        self._t = zh_text_en

    def sentences(self, text):
        out = _split(self._cc.convert(text.strip()), r"(?<=[。！？；…!?])", lambda s: len(self._HAN.findall(s)), 50)
        return [s if re.search(r"[。！？…!?.][”\"’）)]*$", s) else s + "。" for s in out if re.search(r"\w", s)]

    def phonemize(self, sentence):
        return self._t.phonemize(sentence)


# ----------------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------------
class TinyTTS:
    def __init__(self, lang="en", model_dir=None, threads=1):
        d = Path(model_dir) if model_dir else MODELS / lang
        self.lang = lang
        self.vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        self.voices = np.load(d / "voices.npy").astype(np.float32)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(d / f"tiny_tts_{lang}.onnx"), so, providers=["CPUExecutionProvider"])
        self._state_inputs = [i for i in self.sess.get_inputs() if i.name not in _FIXED_INPUTS]
        self._outputs = [o.name for o in self.sess.get_outputs()]
        self._frontend = None

    @property
    def frontend(self):
        if self._frontend is None:
            self._frontend = EnglishFrontend() if self.lang == "en" else ChineseFrontend()
        return self._frontend

    def phonemes_to_ids(self, ps):
        return [0, *[self.vocab[c] for c in ps if c in self.vocab], 0]

    def _rows(self, ids):
        """row of voices.npy for every phoneme. The English file has one row per sentence type (. ? !) of the same
        voice; the row of a sentence is chosen by the mark that ends it. The Chinese file has a single row."""
        if len(self.voices) == 1:
            return [0] * len(ids)
        kind = {self.vocab["."]: 0, self.vocab["…"]: 0, self.vocab["?"]: 1, self.vocab["!"]: 2}
        rows, k = [None] * len(ids), None
        for i in range(len(ids) - 1, -1, -1):
            if ids[i] in kind and not (i + 1 < len(ids) and ids[i + 1] in kind):
                k = kind[ids[i]]
            rows[i] = k
        last = next((r for r in reversed(rows) if r is not None), 0)
        return [last if r is None else r for r in rows]

    def _init_state(self):
        # every recurrent state starts at zero, with the shape/dtype declared by the ONNX inputs
        return {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape],
                                 dtype=np.int64 if "int64" in i.type else np.float32) for i in self._state_inputs}

    def stream_ids(self, ids, speed=1.0):
        """Streaming synthesis of one utterance given phoneme ids (with the leading/trailing 0).
        Yields float32 audio chunks at 24 kHz; state is carried from step to step.
        speed: 0.7 (slower) to 1.3 (faster); it changes the timing, not the pitch."""
        if not 0.7 <= speed <= 1.3:
            raise ValueError("speed must be between 0.7 and 1.3")
        rows = self._rows(ids)
        st = self._init_state()
        pos = 0
        while pos < len(ids):
            c = 1   # up to CHUNK phonemes, never across two sentence types
            while c < CHUNK and pos + c < len(ids) and rows[pos + c] == rows[pos]:
                c += 1
            out = self.sess.run(None, {"phoneme_chunk": np.array([ids[pos:pos + c + LOOKAHEAD]], np.int64),
                                       "voice_vec": self.voices[rows[pos]:rows[pos] + 1], "commit_len": np.array([c], np.int64),
                                       "speed": np.array([speed], np.float32), **st})
            r = dict(zip(self._outputs, out))
            st = {i.name: r["new_" + i.name] for i in self._state_inputs}
            pos += c
            yield out[0].reshape(-1)

    def stream(self, text, speed=1.0):
        """Streaming synthesis of arbitrary text: split into sentence groups of training-like length,
        each synthesised as one utterance (state reset in between)."""
        for sent in self.frontend.sentences(text):
            ids = self.phonemes_to_ids(self.frontend.phonemize(sent))
            if len(ids) > 2:
                yield from self.stream_ids(ids, speed)

    def synthesize(self, text, speed=1.0):
        chunks = list(self.stream(text, speed))
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


# ----------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lang", choices=["en", "zh"], default="en")
    ap.add_argument("--text", help="text to speak (default: read from stdin)")
    ap.add_argument("--speed", type=float, default=1.0, help="0.7 (slower) to 1.3 (faster), default 1")
    ap.add_argument("-o", "--out", default="out.wav", help="output wav path")
    ap.add_argument("--play", action="store_true", help="also play chunks as they are produced (needs `pip install sounddevice`)")
    ap.add_argument("--phonemes", action="store_true", help="print the phoneme string of each sentence")
    ap.add_argument("--ids", help="JSON file with phoneme ids instead of text: [id, ...] or [[id, ...], ...]; "
                                  "with the list form, --out is a directory and one wav per item is written")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(argv)

    import soundfile as sf
    tts = TinyTTS(a.lang, threads=a.threads)

    if a.ids:
        data = json.loads(Path(a.ids).read_text())
        if data and isinstance(data[0], list):
            od = Path(a.out)
            od.mkdir(parents=True, exist_ok=True)
            for k, ids in enumerate(data):
                sf.write(od / f"{k:03d}.wav", np.concatenate(list(tts.stream_ids(ids, a.speed))), SAMPLE_RATE)
            print(f"wrote {len(data)} wav files to {od}")
        else:
            sf.write(a.out, np.concatenate(list(tts.stream_ids(data, a.speed))), SAMPLE_RATE)
            print(f"wrote {a.out}")
        return

    text = a.text if a.text is not None else sys.stdin.read()
    if a.phonemes:
        for s in tts.frontend.sentences(text):
            print(tts.frontend.phonemize(s))
    player = None
    if a.play:
        import sounddevice as sd
        player = sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        player.start()
    tts.frontend.phonemize("Hi." if a.lang == "en" else "你好。")  # load the G2P before timing
    list(tts.stream_ids([0, 0]))  # and run the model once
    t0 = time.perf_counter()
    first, chunks = None, []
    for ch in tts.stream(text, a.speed):
        if first is None:
            first = time.perf_counter() - t0
        chunks.append(ch)
        if player is not None:
            player.write(ch.reshape(-1, 1))
    wall = time.perf_counter() - t0
    if player is not None:
        player.stop()
    audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    sf.write(a.out, audio, SAMPLE_RATE)
    dur = len(audio) / SAMPLE_RATE
    if dur:
        print(f"wrote {a.out}: {dur:.2f} s audio, first chunk after {first * 1000:.0f} ms, "
              f"{dur / wall:.1f}x real time (including G2P)")
    else:
        print("nothing to say (no pronounceable text)")


if __name__ == "__main__":
    main()
