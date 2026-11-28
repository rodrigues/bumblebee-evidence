# Qwen3-TTS in Bumblebee: evidence

This repository backs the change that lets Elixir speak text with Qwen3-TTS in Bumblebee, on branch `qwen3-tts`, from `main`:

- `Bumblebee.Audio.Qwen3TTS`, with the talker, which predicts the first code of each frame, as `:for_speech_generation`, and the code predictor, which predicts the other codes of the frame, as `:code_predictor`, both from one checkpoint.
- `Bumblebee.Audio.Qwen3TTSTokenizer`, the speech tokenizer's decoder, which turns frames of codes into a 24 kHz waveform, as `:decoder`.
- `Bumblebee.Audio.TextToSpeechQwen3TTS`, which builds the voice design prompt and generates frames greedily or by sampling.

The reference is qwen-tts 0.1.1, Qwen's own package, on transformers 4.57.3: transformers has no Qwen3-TTS model.

Every result is in [`bumblebee/outputs/`](bumblebee/outputs), so nothing needs running to read it; [Reproduce](#reproduce), at the end, reruns everything.
All runs were on macOS (Apple M5 Pro, 64 GiB), with Elixir 1.20.5 and OTP 29.1.2.

## Bumblebee matches qwen-tts

[`reference.py`](bumblebee/reference.py) builds two tiny random checkpoints in [`checkpoints/`](bumblebee/checkpoints) and records their outputs in [`reference.json`](bumblebee/outputs/reference.json).
Every parameter is drawn at random, including those that initialization leaves constant, and the decoder's last convolution is scaled so the waveform peaks at 0.8, inside the clamp to [-1, 1].

| Checkpoint | Exercises |
|---|---|
| [tiny-random-Qwen3TTSForConditionalGeneration](bumblebee/checkpoints/tiny-random-Qwen3TTSForConditionalGeneration) | the talker on a voice design prompt and a full frame, the code predictor, whose hidden size differs from the talker's, and 11 greedy frames |
| [tiny-random-Qwen3TTSTokenizerV2Model](bumblebee/checkpoints/tiny-random-Qwen3TTSTokenizerV2Model) | the decoder on 10 frames, with a sliding window of 4 frames |

The tests in the branch check these within 1e-4, and [`tests.txt`](bumblebee/outputs/tests.txt) shows them passing, run by [`tests.sh`](bumblebee/tests.sh) because the `bumblebee-testing` repositories they name do not exist yet.
Run by hand, the talker's logits are within 1.2e-7, the code predictor's within 1.8e-7, the waveform within 8.4e-6, and the greedy frames identical.

Two details are not visible in the code at first sight:

- PyTorch's transposed convolution is a convolution with the kernel flipped, and Axon's is not, so the model's parameter mapping flips it. Without the flip the waveform is off by 0.9; with a window one frame wider than the reference's, by 6e-3.
- qwen-tts returns at most `max_new_tokens - 1` frames, because it completes a frame in the step after its first code is chosen. Bumblebee returns at most `max_new_tokens`; when the speech ends on its own, both return the same frames.

## A real checkpoint: Qwen3-TTS-12Hz-1.7B-VoiceDesign

[`reference_1_7b.py`](bumblebee/reference_1_7b.py) speaks a sentence of Dom Casmurro greedily in float32 on the CPU, and [`bumblebee_1_7b.exs`](bumblebee/bumblebee_1_7b.exs) does the same in Bumblebee on EXLA ([`results-1.7b.md`](bumblebee/outputs/results-1.7b.md)):

| Check | Result |
|---|---|
| prompt and instruction token ids, from Qwen3's tokenizer | identical |
| greedy frames | all 399 identical |
| talker's first code, teacher forced | 399 of 399 |
| code predictor's codes, teacher forced | 5985 of 5985 |
| waveform of the reference's codes | within 1.6e-6 |

The checkpoint has no `tokenizer.json`, so the script uses `Qwen/Qwen3-0.6B`'s, which gives the same ids; the three speech tokens are put in by id.

Greedy decoding is a poor way to speak: both qwen-tts and Bumblebee drop the end of the sentence and run on for 20 seconds without speech, to the limit of 400 frames.
qwen-tts samples by default, which is what [`speak.exs`](bumblebee/speak.exs) does.

## Speed on the GPU

[`emlx_1_7b.exs`](bumblebee/emlx_1_7b.exs) repeats the greedy run on EMLX ([`results-emlx-1.7b.md`](bumblebee/outputs/results-emlx-1.7b.md)):

| Type | MLX_ENABLE_TF32 | Frames identical | Per frame | Speed |
|---|---|---|---|---|
| float32 | 0 | all 399 | 83.9 ms | 0.95 times real time |
| bfloat16 | default | none | 46.1 ms | 1.7 times real time |

A frame is 80 ms of audio.
In bfloat16 the first code already differs from float32's, so bfloat16 is judged by what it says instead.

[`speak.exs`](bumblebee/speak.exs) samples, with qwen-tts's defaults (top 50, temperature 0.9, repetition penalty 1.05), in bfloat16 on EMLX ([`speak.md`](bumblebee/outputs/speak.md)):

| Sample | Audio | Generation |
|---|---|---|
| [pt-narrator](bumblebee/outputs/speak-pt-narrator.wav) | 11.2 s | 17.0 s |
| [en-narrator](bumblebee/outputs/speak-en-narrator.wav) | 8.6 s | 13.1 s |

Whisper large-v3-turbo transcribes both word for word.
Sampling takes about 120 ms per frame against greedy's 46 ms; I have not profiled the difference, and I expect it is the 16 round trips to the host in each frame.

## Not done

- Voice cloning: the Base checkpoints need the speech tokenizer's encoder and a speaker encoder, which are not implemented.
- Decoding more than 300 frames: qwen-tts decodes long speech in chunks of 300 frames with 25 frames of context, and Bumblebee decodes in one pass, which differs from it beyond 300 frames.
- A serving, and generation in one compiled loop.
- Batches of more than one text.

## Reproduce

```sh
cd bumblebee
uv run reference.py
BUMBLEBEE_PATH=path/to/bumblebee ./tests.sh
uv run reference_1_7b.py path/to/snapshot
BUMBLEBEE_PATH=path/to/bumblebee SNAPSHOT=path/to/snapshot elixir bumblebee_1_7b.exs
MLX_ENABLE_TF32=0 TYPE=f32 BUMBLEBEE_PATH=path/to/bumblebee SNAPSHOT=path/to/snapshot elixir emlx_1_7b.exs
TYPE=bf16 BUMBLEBEE_PATH=path/to/bumblebee SNAPSHOT=path/to/snapshot elixir emlx_1_7b.exs
BUMBLEBEE_PATH=path/to/bumblebee SNAPSHOT=path/to/snapshot elixir speak.exs
```

The 1.7B scripts read the checkpoint from a local snapshot, so download `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` first with `hf download`.
