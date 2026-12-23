# tiny-tts

Streaming text-to-speech in **1.45 MB**: one INT8 ONNX model for English and one for Mandarin Chinese,
8 voices each, 24 kHz output, ~70–100× faster than real time on a **single CPU core**.

| | English | Chinese (Mandarin) |
|---|---|---|
| model file | `models/en/tiny_tts_en.onnx` — 1,451,817 bytes | `models/zh/tiny_tts_zh.onnx` — 1,451,858 bytes |
| voices | af_heart, af_bella, af_nicole, am_adam, am_fenrir, am_michael, bf_emma, bm_lewis | zf_075, zf_036, zf_094, zf_004, zm_064, zm_081, zm_095, zm_029 |
| text front-end | misaki English G2P (US lexicon for `a*` voices, GB for `b*`) | misaki ZHG2P v1.1 + OpenCC + misaki text normaliser |

The runtime needs only `onnxruntime` and `numpy`; the text front-end is [misaki](https://github.com/hexgrad/misaki)
(no PyTorch required). Training code is not part of this repository.

## Quick start

```bash
git clone https://github.com/hoveychen/tiny-tts.git
cd tiny-tts
python3 -m venv .venv && . .venv/bin/activate      # tested with Python 3.11
pip install -r requirements.txt

python tiny_tts.py --lang en --voice af_heart \
  --text "Hi there! This tiny model is only one and a half megabytes, yet it speaks in real time." -o en.wav
python tiny_tts.py --lang zh --voice zf_075 \
  --text "你好！这个模型只有一点五兆，却能在一个处理器核心上实时说话。" -o zh.wav
```

Other options: `--list-voices`, `--phonemes` (print the phoneme string), `--threads N`, text from stdin when
`--text` is omitted, and `--play` to hear the audio while it is being generated (needs `pip install sounddevice`).

### Python

```python
from tiny_tts import TinyTTS, SAMPLE_RATE   # 24000

tts = TinyTTS("en")                        # or TinyTTS("zh")
for chunk in tts.stream("Hello! Nice to meet you.", voice="am_michael"):
    play(chunk)                            # float32 mono numpy array; first chunk ~10 ms after the call
                                           # (the very first call also loads the G2P, which takes a second or two)

audio = tts.synthesize("Hello again.", voice="bf_emma")   # whole utterance at once
```

`tts.stream_ids(ids, voice)` synthesises from phoneme ids directly (ids from `models/<lang>/vocab.json`,
with a `0` at both ends), if you want to use your own front-end.

## Measured

Quality on a 160-sentence held-out set (8 voices × 20 sentences, none seen in training); UTMOS is
`utmos22_strong`, Chinese CER is from FireRedASR2-AED:

| | tiny-tts | teacher (Kokoro-82M / Kokoro-82M-v1.1-zh) |
|---|---|---|
| English UTMOS | 4.06 | 4.22 |
| Chinese UTMOS | 3.82 | 4.15 |
| Chinese CER | 1.50 % | |

UTMOS is trained on English speech, so the absolute Chinese values mean less than the comparison.
Per-voice English UTMOS ranges from 4.38 (af_heart, am_fenrir) down to 3.08 (af_nicole).

Speed, streaming exactly as `tiny_tts.py` does (onnxruntime 1.32, one thread):

| machine | English | Chinese |
|---|---|---|
| one core of a Linux server CPU | 72× real time | 78× real time |
| Apple M4, one thread | 85× real time, first chunk 7 ms | 103× real time, first chunk 8 ms |

## How it works

Each language is a single ONNX "step" model that turns phonemes into waveform incrementally. The caller feeds
**8 phonemes to commit plus up to 8 phonemes of look-ahead** per step and gets back that step's audio and the
updated recurrent state, which is passed into the next step. `tiny_tts.py` contains the whole loop
(`TinyTTS.stream_ids`, about 15 lines) if you want to port it to another language or runtime.

| input | shape / type | meaning |
|---|---|---|
| `phoneme_chunk` | int64 `[1, C]` | phoneme ids `ids[pos : pos + commit + 8]` |
| `commit_len` | int64 `[1]` | how many of them to commit this step (8, or fewer at the end) |
| `voice_vec` | float32 `[1, 224]` | one row of `models/<lang>/voices.npy` (row order in `voices.json`) |
| `enc_kv`, `dec_kv`, `enc_pos`, `dec_pos`, `stem_buf`, `conv_buf`, `phase_state`, `ola_tail` | see the model | recurrent state; start from zeros of the declared shape and dtype |

Outputs: `audio_chunk` (float32, 24 kHz) followed by `new_<state>` for every state input.
Attention caches are fixed-size windows, so utterance length is unbounded; the script still splits long text
into training-sized pieces (up to 40 words in English, 50 characters in Chinese) and resets the state between them.

The models were distilled from audio synthesised by Kokoro-82M (English) and Kokoro-82M-v1.1-zh (Chinese),
with the architecture of chotu-tts. The vocoder builds a pulse-train excitation whose phase is carried from step to step
and shapes it with an inverse STFT. Weights are quantised to INT8 per channel with quantisation-aware training,
including the output head.

## Text front-end notes

The front-end reproduces the preprocessing used for the training data; changing it moves the phoneme distribution
away from what the model learned.

- English: misaki `G2P(trf=False, fallback=None)`. Words missing from misaki's lexicon are skipped with a warning
  (there is no espeak fallback). Numbers are spelled out by misaki.
- Chinese: traditional → simplified (OpenCC), misaki's text normaliser (numbers, dates, units), punctuation
  mapping, then `ZHG2P(version="1.1")`. Latin letters are removed with a warning; the Chinese model was trained
  on Chinese-only text and cannot read English words.
- `misaki` is installed without its `[en]` extra because that extra pulls in PyTorch, which the
  non-transformer English G2P does not use. `requirements.txt` lists the pieces actually needed.

## License and acknowledgements

Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) and
  [Kokoro-82M-v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) (Apache-2.0) are the teacher models.
  `models/*/vocab.json` are copied from their `config.json`; no Kokoro weights are included. Voice names follow
  the Kokoro voices each voice was trained to imitate.
- [chotu-tts](https://github.com/KingNish24/chotu-tts) by KingNish24 (Apache-2.0): the model architecture follows
  it, and its training code served as a reference. No chotu-tts weights or synthesised outputs were used.
- [misaki](https://github.com/hexgrad/misaki) (Apache-2.0) is the G2P front-end.
