# tiny-tts

**[▶ Try it in your browser](https://hoveychen.github.io/tiny-tts/)**: type Chinese, English or both in one sentence and hear it.
Nothing to install; the page downloads 3.3 MB once and computes the voice on your device. Your text is not sent anywhere.

There are two generations in this repository:

- **One model for Chinese and English** (new, `docs/`): one voice, a calm, cool-toned woman, that can change language inside a sentence.
  1.18 MB, run by an engine of our own written in Rust (here compiled to WebAssembly) that also turns text into phonemes, without ONNX or Python.
- **One model per language** (below): ONNX files with a Python script.

## The bilingual model in the browser

| file | bytes | what |
|---|---|---|
| `docs/bi3.tts` | 1,177,656 | the INT8 model: three voice rows for statements, questions, exclamations |
| `docs/zh-en.g2p` | 1,609,652 | pronunciation dictionary for both languages, with a small network for unknown words |
| `docs/tts.wasm` | 576,406 | text to phonemes, synthesis |
| `docs/index.html`, `docs/worker.js` | | the page |

It needs a browser with WebAssembly SIMD (Chrome 91, Firefox 89, Safari 16.4 or later). In Chrome on an Apple M4 one second of
sound takes about 0.03 s to compute, on one thread, and the first sound comes after 10 to 40 ms. Phones were not measured.
To run a copy, serve `docs/` over HTTP, for example `python3 -m http.server -d docs`; opening the file directly does not work.

Known limits: some sentence pauses are longer than natural; numbers next to an English product name inside Chinese text are read in Chinese; rare names may be misread.

# One model per language

Streaming text-to-speech in **1.45 MB**: one INT8 ONNX model for English and one for Mandarin Chinese,
one voice each, adjustable speed, 24 kHz output, about **70× faster than real time on a single CPU thread**.

| | English | Chinese (Mandarin) |
|---|---|---|
| model file | `models/en/tiny_tts_en.onnx` — 1,451,921 bytes | `models/zh/tiny_tts_zh.onnx` — 1,451,971 bytes |
| voice | a young American woman | a calm, cool-toned woman |
| reads | English | Chinese, including English words, acronyms and letters inside Chinese sentences |
| speed | 0.7–1.3× | 0.7–1.3× |
| text front-end | `en_text.py` (misaki US G2P + espeak-ng for unknown words) | `zh_text_en.py`, `zh_text.py` (misaki ZHG2P 1.1 + number rules) |

**[▶ Listen to samples of these two models](https://hoveychen.github.io/tiny-tts/samples.html)** (files in [`docs/samples`](docs/samples)).

Both voices are synthetic: they were designed from a written description. No real person was cloned.

**License: the models are for non-commercial use only (CC BY-NC 4.0); the code is Apache-2.0; the pronunciation dictionary `docs/zh-en.g2p` is CC BY-SA 4.0.** See [below](#license-and-acknowledgements).

## Quick start

```bash
git clone https://github.com/hoveychen/tiny-tts.git
cd tiny-tts
python3 -m venv .venv && . .venv/bin/activate      # tested with Python 3.11
pip install -r requirements.txt

python tiny_tts.py --lang en \
  --text "Hi there! This tiny model is only one and a half megabytes. Would you believe it speaks in real time?" -o en.wav
python tiny_tts.py --lang zh --speed 0.9 \
  --text "你好！这个模型只有1.5兆，却能在一个处理器核心上实时说话。明天下午3点，记得把PPT发到我的邮箱。" -o zh.wav
```

Other options: `--phonemes` (print the phoneme string), `--threads N`, text from stdin when `--text` is omitted,
and `--play` to hear the audio while it is being generated (needs `pip install sounddevice`).

### Python

```python
from tiny_tts import TinyTTS, SAMPLE_RATE   # 24000

tts = TinyTTS("en")                        # or TinyTTS("zh")
for chunk in tts.stream("Hello! Nice to meet you.", speed=1.0):
    play(chunk)                            # float32 mono numpy array
                                           # (the very first call also loads the G2P, which takes a few seconds)

audio = tts.synthesize("Hello again.")     # whole utterance at once
```

`tts.stream_ids(ids, speed)` synthesises from phoneme ids directly (ids from `models/<lang>/vocab.json`,
with a `0` at both ends), if you want to use your own front-end.

## Measured

On sentences not used in training, INT8 models, at 0.7× / 1× / 1.3× speed:

| | |
|---|---|
| English word error rate, 104 sentences, 1× | 0.53 % (Whisper large), 0.18 % (Qwen3-ASR) |
| Chinese character errors, 76 sentences, 1302 characters | 29 / 26 / 32 |
| English words inside Chinese (64 words not in training) recognised by both of two ASR systems | 52 / 55 / 50 |

Speed of the English model on an Apple M4, one onnxruntime 1.32 thread, streaming as `tiny_tts.py` does: 69–78× real time
(without G2P), first chunk after about 10 ms. The Chinese model has the same architecture and size; it was not timed separately.

Known limits:

- Some English names inside Chinese text are unreliable (Spotify, GitHub, Figma).
- At 1.3× the English voice drifts slightly from its normal timbre.
- The English front-end raises `ValueError` for text it cannot read, such as URLs.
- Judged by ear by a single listener; there was no formal listening test.

## How it works

Each language is a single ONNX "step" model that turns phonemes into waveform incrementally. The caller feeds
**up to 8 phonemes to commit plus up to 8 phonemes of look-ahead** per step and gets back that step's audio and the
updated recurrent state, which is passed into the next step. `tiny_tts.py` contains the whole loop
(`TinyTTS.stream_ids`) if you want to port it to another language or runtime.

| input | shape / type | meaning |
|---|---|---|
| `phoneme_chunk` | int64 `[1, C]` | phoneme ids `ids[pos : pos + commit + 8]` |
| `commit_len` | int64 `[1]` | how many of them to commit this step (1–8) |
| `voice_vec` | float32 `[1, 224]` | one row of `models/<lang>/voices.npy` |
| `speed` | float32 `[1]` | 0.7 (slower) to 1.3 (faster); pass it on every step |
| `enc_kv`, `dec_kv`, `enc_pos`, `dec_pos`, `stem_buf`, `conv_buf`, `phase_state`, `ola_tail` | see the model | recurrent state; start from zeros of the declared shape and dtype |

Outputs: `audio_chunk` (float32, 24 kHz) followed by `new_<state>` for every state input.

**English intonation.** `models/en/voices.npy` has three rows. They are the same voice for three sentence types:
0 = statement (`.` `…`), 1 = question (`?`), 2 = exclamation (`!`). The row is chosen by the mark that ends the sentence,
and a step must not span two sentence types; `TinyTTS` does both. With the wrong row nothing fails, but questions sound flat.
The Chinese file has a single row.

Attention caches are fixed-size windows, so utterance length is unbounded; the script still splits long text
into training-sized pieces (up to 40 words in English, 50 characters in Chinese) and resets the state between them.

The models were distilled from audio synthesised by Qwen3-TTS, with the architecture of chotu-tts. The vocoder builds a
pulse-train excitation whose phase is carried from step to step and shapes it with an inverse STFT. Weights are quantised
to INT8 per channel, including the output head. Training code is not part of this repository.

## Text front-end notes

The front-end reproduces the preprocessing used for the training data; changing it moves the phoneme distribution
away from what the model learned.

- `misaki` is installed without its `[en]` extra because that extra pulls in PyTorch, which the
  non-transformer English G2P does not use. `requirements.txt` lists the pieces actually needed.
- English words missing from misaki's dictionary (many names) are pronounced by espeak-ng. It exits the process when its data
  directory has a very long path (seen above about 160 characters), so keep the virtual environment on a short path.

## Earlier version

The first release had 8 voices per language, imitated Kokoro, and was Apache-2.0 throughout. It sounded noticeably more robotic.
It is still in the history, under its original license: `git checkout 656cb92`.

## License and acknowledgements

- **Models** (`docs/bi3.tts` and everything in `models/` except the `vocab.json` files) and the **samples** in `docs/samples`: [CC BY-NC 4.0](models/LICENSE), non-commercial use only.
- **Code**, including `docs/tts.wasm`: Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
- **Pronunciation dictionary** `docs/zh-en.g2p`: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), because it contains data from
  [CC-CEDICT](https://cc-cedict.org/). All its sources: [docs/THIRD-PARTY.txt](docs/THIRD-PARTY.txt).

- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) (Apache-2.0) is the teacher model and generated both voices.
- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) and
  [Kokoro-82M-v1.1-zh](https://huggingface.co/hexgrad/Kokoro-82M-v1.1-zh) (Apache-2.0): `models/*/vocab.json` are copied from
  their `config.json`, and the previous version of these models, from which this one was trained further, imitated them.
- [chotu-tts](https://github.com/KingNish24/chotu-tts) by KingNish24 (Apache-2.0): the model architecture follows
  it, and its training code served as a reference. No chotu-tts weights or synthesised outputs were used.
- [misaki](https://github.com/hexgrad/misaki) (Apache-2.0) is the G2P front-end;
  [espeak-ng](https://github.com/espeak-ng/espeak-ng) (GPL-3.0) is an installed dependency, not included here.
