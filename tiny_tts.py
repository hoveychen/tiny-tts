#!/usr/bin/env python3
"""tiny-tts: streaming text-to-speech with ~1.45 MB INT8 ONNX models (English and Mandarin Chinese).

Runtime: onnxruntime + numpy (+ soundfile for writing wav). Text front-end: misaki G2P, configured exactly
as it was when the training data was phonemized.

    python tiny_tts.py --lang en --voice af_heart --text "Hello world." -o hello.wav
    python tiny_tts.py --lang zh --voice zf_075 --text "你好，欢迎使用。" -o nihao.wav

Library use:

    from tiny_tts import TinyTTS
    tts = TinyTTS("en")
    for chunk in tts.stream("Hello world.", voice="af_heart"):   # float32 mono chunks, 24 kHz
        ...
"""
import argparse
import json
import re
import sys
import time
import unicodedata
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 24000
CHUNK = 8       # phonemes committed per step
LOOKAHEAD = 8   # extra phonemes the model may look at (not committed)
MODELS = Path(__file__).resolve().parent / "models"
_FIXED_INPUTS = {"phoneme_chunk", "voice_vec", "commit_len"}


# ----------------------------------------------------------------------------------------------------------
# Text front-ends (mirror the normalisation + G2P used to build the training data)
# ----------------------------------------------------------------------------------------------------------
class EnglishFrontend:
    """misaki English G2P without the transformer model and without an espeak fallback.
    American voices (a*) use the US lexicon, British voices (b*) the GB lexicon, as in training."""
    _SENT_SPLIT = re.compile(r"(?<=[.!?])[\"')]?\s+(?=[\"'(]?[A-Z0-9])")

    def __init__(self):
        self._g2p = {}

    @staticmethod
    def _norm(t):
        t = unicodedata.normalize("NFKC", t)
        return (t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
                .replace("\u2014", " - ").replace("\u2013", "-").replace("\u2026", "..."))

    def _get(self, british):
        if british not in self._g2p:
            from misaki import en
            self._g2p[british] = en.G2P(trf=False, british=british, fallback=None)
        return self._g2p[british]

    MAX_WORDS = 40  # training utterances were 3-40 words; consecutive sentences are packed up to this length

    def sentences(self, text):
        text = re.sub(r"\s+", " ", self._norm(text)).strip()
        out, cur = [], ""
        for s in (s.strip() for s in self._SENT_SPLIT.split(text) if s.strip()):
            if cur and len((cur + " " + s).split()) > self.MAX_WORDS:
                out.append(cur)
                cur = s
            else:
                cur = f"{cur} {s}" if cur else s
        if cur:
            out.append(cur)
        return out

    def phonemize(self, sentence, voice):
        ps, tokens = self._get(voice.startswith("b"))(sentence)
        oov = [t.text for t in tokens if t.phonemes is None and t.text.strip()]
        if oov:
            warnings.warn(f"no pronunciation for {oov}; these words are skipped")
        return ps


class ChineseFrontend:
    """misaki ZHG2P(version='1.1') with OpenCC t2s + misaki's text normaliser, as in training.
    Latin letters are not supported (the training data contained none) and are removed."""
    _CJK = re.compile(r"[\u4e00-\u9fff]")
    _LATIN = re.compile(r"[A-Za-z\uff21-\uff3a\uff41-\uff5a]+")
    MAX_CJK = 50  # training utterances were packed into chunks of at most 50 Chinese characters

    def __init__(self):
        import opencc
        from misaki import zh
        from misaki.zh_normalization.text_normalization import TextNormalizer
        self._cc = opencc.OpenCC("t2s")
        self._tn = TextNormalizer()
        self._g2p = zh.ZHG2P(version="1.1", en_callable=None)

    @staticmethod
    def _norm_punct(s):
        s = s.replace("\u3000", "").replace(" ", "").replace("\t", "")
        s = re.sub(r"\.{3,}|。{2,}|…+", "…", s)
        s = re.sub(r"[!！]+", "！", s)
        s = re.sub(r"[?？]+", "？", s)
        s = s.replace(",", "，").replace(";", "；").replace(":", "：").replace("(", "（").replace(")", "）")
        s = re.sub(r"[‘’'「」『』《》【】\"]", lambda m: "“" if m.group() in "‘「『《【" else "”", s)
        s = re.sub(r"“([^”]*)$", r"\1", s)
        s = s.replace("·", "").replace("•", "").replace("－", "—").replace("~", "").replace("～", "")
        return re.sub(r"—+", "—", s)

    def sentences(self, text):
        t = self._cc.convert(text.strip())
        if self._LATIN.search(t):
            warnings.warn("Latin letters are not supported by the Chinese model and are removed")
            t = self._LATIN.sub("", t)
        t = t.translate({ord(c): ord(c) - 0xFEE0 for c in "０１２３４５６７８９％．"})
        t = self._norm_punct(self._tn.normalize_sentence(t))
        out, cur = [], ""
        for p in (p for p in re.split(r"(?<=[。！？；…])", t) if p):
            if cur and len(self._CJK.findall(cur + p)) > self.MAX_CJK:
                out.append(cur)
                cur = p
            else:
                cur += p
        if cur:
            out.append(cur)
        res = []
        for c in out:
            c = c.lstrip("，。！？、：；…—”）").strip()
            if not self._CJK.search(c):
                continue
            if not re.search(r"[。！？…]$", c):
                c += "。"
            res.append(c)
        return res

    def phonemize(self, sentence, voice):
        ps, _ = self._g2p(sentence)
        return ps or ""


# ----------------------------------------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------------------------------------
class TinyTTS:
    def __init__(self, lang="en", model_dir=None, threads=1):
        d = Path(model_dir) if model_dir else MODELS / lang
        self.lang = lang
        self.vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
        self.voice_names = json.loads((d / "voices.json").read_text(encoding="utf-8"))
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

    def voice_index(self, voice):
        if isinstance(voice, int):
            return voice
        if voice not in self.voice_names:
            raise ValueError(f"unknown voice {voice!r}; available: {', '.join(self.voice_names)}")
        return self.voice_names.index(voice)

    def phonemes_to_ids(self, ps):
        return [0, *[self.vocab[c] for c in ps if c in self.vocab], 0]

    def _init_state(self):
        # every recurrent state starts at zero, with the shape/dtype declared by the ONNX inputs
        return {i.name: np.zeros([d if isinstance(d, int) else 1 for d in i.shape],
                                 dtype=np.int64 if "int64" in i.type else np.float32) for i in self._state_inputs}

    def stream_ids(self, ids, voice):
        """Streaming synthesis of one utterance given phoneme ids (with the leading/trailing 0).
        Yields float32 audio chunks at 24 kHz; state is carried from step to step."""
        v = self.voice_index(voice)
        vec = self.voices[v:v + 1]
        st = self._init_state()
        pos = 0
        while pos < len(ids):
            c = min(CHUNK, len(ids) - pos)
            out = self.sess.run(None, {"phoneme_chunk": np.array([ids[pos:pos + c + LOOKAHEAD]], np.int64),
                                       "voice_vec": vec, "commit_len": np.array([c], np.int64), **st})
            r = dict(zip(self._outputs, out))
            st = {i.name: r["new_" + i.name] for i in self._state_inputs}
            pos += c
            yield out[0].reshape(-1)

    def stream(self, text, voice):
        """Streaming synthesis of arbitrary text: split into sentence groups of training-like length,
        each synthesised as one utterance (state reset in between)."""
        for sent in self.frontend.sentences(text):
            ps = self.frontend.phonemize(sent, self.voice_names[self.voice_index(voice)])
            ids = self.phonemes_to_ids(ps)
            if len(ids) > 2:
                yield from self.stream_ids(ids, voice)

    def synthesize(self, text, voice):
        chunks = list(self.stream(text, voice))
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)


# ----------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--lang", choices=["en", "zh"], default="en")
    ap.add_argument("--voice", help="voice name (default: first voice of the language)")
    ap.add_argument("--text", help="text to speak (default: read from stdin)")
    ap.add_argument("-o", "--out", default="out.wav", help="output wav path")
    ap.add_argument("--play", action="store_true", help="also play chunks as they are produced (needs `pip install sounddevice`)")
    ap.add_argument("--phonemes", action="store_true", help="print the phoneme string of each sentence")
    ap.add_argument("--ids", help="JSON file with phoneme ids instead of text: [id, ...] or [[voice_index, [id, ...]], ...]; "
                                  "with the list form, --out is a directory and one wav per item is written")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--list-voices", action="store_true")
    a = ap.parse_args(argv)

    import soundfile as sf
    tts = TinyTTS(a.lang, threads=a.threads)
    if a.list_voices:
        print("\n".join(tts.voice_names))
        return
    voice = a.voice or tts.voice_names[0]

    if a.ids:
        data = json.loads(Path(a.ids).read_text())
        if data and isinstance(data[0], list):
            od = Path(a.out)
            od.mkdir(parents=True, exist_ok=True)
            for k, (v, ids) in enumerate(data):
                sf.write(od / f"{k:03d}.wav", np.concatenate(list(tts.stream_ids(ids, v))), SAMPLE_RATE)
            print(f"wrote {len(data)} wav files to {od}")
        else:
            sf.write(a.out, np.concatenate(list(tts.stream_ids(data, voice))), SAMPLE_RATE)
            print(f"wrote {a.out}")
        return

    text = a.text if a.text is not None else sys.stdin.read()
    if a.phonemes:
        for s in tts.frontend.sentences(text):
            print(tts.frontend.phonemize(s, voice))
    player = None
    if a.play:
        import sounddevice as sd
        player = sd.OutputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        player.start()
    tts.frontend.phonemize("Hi." if a.lang == "en" else "你好。", voice)  # load the G2P before timing
    list(tts.stream_ids([0, 0], voice))  # and run the model once
    t0 = time.perf_counter()
    first, chunks = None, []
    for ch in tts.stream(text, voice):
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
