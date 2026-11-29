# Qwen3-TTS in Bumblebee: evidence

This repository backs the change that lets Elixir speak text with Qwen3-TTS in Bumblebee, on branch `qwen3-tts`, from `main`, and the change that clones a voice with it, on branch `qwen3-tts-clone`, from `qwen3-tts`:

- `Bumblebee.Audio.Qwen3TTS`, with the talker, which predicts the first code of each frame, as `:for_speech_generation`, and the code predictor, which predicts the other codes of the frame, as `:code_predictor`, both from one checkpoint.
- `Bumblebee.Audio.Qwen3TTSTokenizer`, the speech tokenizer's decoder, which turns frames of codes into a 24 kHz waveform, as `:decoder`.
- `Bumblebee.Audio.TextToSpeechQwen3TTS`, which builds the voice design prompt and generates all the frames in one compiled loop, built as `Bumblebee.Text.Generation` is and with its logits processors, greedily or by sampling.
- For cloning, the speaker encoder of the Base checkpoints, as `:speaker_encoder`, with `Bumblebee.Audio.Qwen3TTSFeaturizer` for its mel spectrogram; the speech tokenizer's encoder, from Kyutai's Mimi codec, as `:encoder`; and the clone prompts, from the speaker embedding alone or fully, from a recording's codes and transcript.
- `Bumblebee.Audio.text_to_speech_qwen3_tts/6`, the serving, which takes the talker, the code predictor, the decoder, a tokenizer and a generation config, and turns a text, or a list of texts, into audio, with `:compile` as the other generation servings; on the clone branch, it also takes the speaker encoder, its featurizer and the encoder as options, and clones the voice of a `:reference` recording, one input at a time and without `:compile`.
- `:repetition_penalty` in `Bumblebee.Text.GenerationConfig`, with its logits processor, shared with text generation, because Qwen3-TTS's generation config sets it.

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

The tests in the branch check these within 1e-4, and run the serving end to end on them; [`tests.txt`](bumblebee/outputs/tests.txt) shows them passing, run by [`tests.sh`](bumblebee/tests.sh) because the `bumblebee-testing` repositories they name do not exist yet.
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

## The serving

[`serving.exs`](bumblebee/serving.exs) runs the serving as its documentation does, loading everything from the Hub, with the checkpoint's own generation config: sampling with top 50, temperature 0.9 and repetition penalty 1.05.
It speaks a sentence of Pride and Prejudice from seed 0 in float32 on EXLA, and Bumblebee's Whisper serving transcribes the result ([`serving.md`](bumblebee/outputs/serving.md)):

| Check | Result |
|---|---|
| audio | [serving.wav](bumblebee/outputs/serving.wav), 9.4 s |
| time on the CPU, compiling included | 45.8 s |
| Whisper large-v3-turbo transcript | word for word, without two commas |

## Cloning a voice

[`reference_clone.py`](bumblebee/reference_clone.py) builds a tiny random Base checkpoint, gives the tiny speech tokenizer a random encoder in place of the one `reference.py` made, which could not quantize, and records outputs in [`reference-clone.json`](bumblebee/outputs/reference-clone.json).
The decoder's parameters are unchanged, and its test still passes.

| Checkpoint | Exercises |
|---|---|
| [tiny-random-Qwen3TTSForConditionalGeneration-base](bumblebee/checkpoints/tiny-random-Qwen3TTSForConditionalGeneration-base) | the speaker embedding of a 0.3 s waveform's mel spectrogram, the prompt and 11 greedy frames from the embedding alone, and fully from a recording both shorter and longer than the text |
| [tiny-random-Qwen3TTSTokenizerV2Model](bumblebee/checkpoints/tiny-random-Qwen3TTSTokenizerV2Model) | the encoder on 221 samples, not a whole number of frames, whose transformer sees 19 positions |

Two details are not visible in the code at first sight:

- Mimi's encoder transformer is configured with a sliding window, of 250 positions in the real checkpoint and 4 in the tiny one, but transformers' Mimi applies no window: Bumblebee matches it over 19 positions with plain causal attention.
- qwen-tts clones with the text fed one token per frame by default, where voice design puts the whole text in the prompt, so generation takes the text left from the prompt and adds it to the frames, then the padding token.

Two voices are cloned, both designed with VoiceDesign so that no real person's voice is in the repository:

- [`designed-man.wav`](bumblebee/inputs/designed-man.wav), 10.6 s, a soft-spoken hobo from Mississippi, made in bfloat16 on the GPU for another project.
- [`designed-woman.wav`](bumblebee/inputs/designed-woman.wav), 6.6 s, a gravelly diner waitress from Brooklyn, made by [`design_voice_1_7b.py`](bumblebee/design_voice_1_7b.py) in float32 on the CPU from a fixed seed.

[`reference_clone_1_7b.py`](bumblebee/reference_clone_1_7b.py) clones each voice greedily in float32 on the CPU, saying the same sentence, and [`clone_1_7b.exs`](bumblebee/clone_1_7b.exs) does the same in Bumblebee on EXLA ([`results-clone-1.7b.md`](bumblebee/outputs/results-clone-1.7b.md)):

| Check | Man | Woman |
|---|---|---|
| prompt and transcript token ids | identical | identical |
| speaker embedding, with values up to 15.6 | within 1.1e-5 | within 4.0e-6 |
| the clip's codes, frames of 16 | all 2112 identical, 132 frames | all 1328 identical, 83 frames |
| greedy frames, fully | all 96 identical | all 79 identical |
| greedy frames, from the embedding alone | the first 399 identical; both ran to the limit of 400 frames | all 89 identical |

Each clone is decoded to audio by Bumblebee and by qwen-tts, and each pair of 16-bit files agrees to within 1 step, except the woman's full clone, within 4 steps, about 1.2e-4:

| Clone | Bumblebee | qwen-tts |
|---|---|---|
| man, fully | [clone-designed-man-full-1.7b.wav](bumblebee/outputs/clone-designed-man-full-1.7b.wav) | [reference-clone-designed-man-full-1.7b.wav](bumblebee/outputs/reference-clone-designed-man-full-1.7b.wav) |
| man, from the embedding alone | [clone-designed-man-embedding-1.7b.wav](bumblebee/outputs/clone-designed-man-embedding-1.7b.wav) | [reference-clone-designed-man-embedding-1.7b.wav](bumblebee/outputs/reference-clone-designed-man-embedding-1.7b.wav) |
| woman, fully | [clone-designed-woman-full-1.7b.wav](bumblebee/outputs/clone-designed-woman-full-1.7b.wav) | [reference-clone-designed-woman-full-1.7b.wav](bumblebee/outputs/reference-clone-designed-woman-full-1.7b.wav) |
| woman, from the embedding alone | [clone-designed-woman-embedding-1.7b.wav](bumblebee/outputs/clone-designed-woman-embedding-1.7b.wav) | [reference-clone-designed-woman-embedding-1.7b.wav](bumblebee/outputs/reference-clone-designed-woman-embedding-1.7b.wav) |

From the embedding alone, the man's clone runs on past the sentence to the 400-frame limit in both, and the woman's stops on its own.

The audio must be at 24 kHz: qwen-tts resamples with soxr, which Nx cannot match exactly, so resampling is left to the caller.

### Through the serving

[`reference_serving_clone_1_7b.py`](bumblebee/reference_serving_clone_1_7b.py) clones each voice fully with qwen-tts's own `generate_voice_clone`, greedily in float32 on the CPU; it decodes the recording's codes and the generated ones together and cuts the recording's part off.
[`clone_serving.exs`](bumblebee/clone_serving.exs) does the same through the serving, as its documentation does, loading everything from the Hub, and Bumblebee's Whisper serving transcribes the result ([`serving-clone.md`](bumblebee/outputs/serving-clone.md)):

| Voice | Bumblebee | qwen-tts | Samples | Max abs difference | Whisper large-v3-turbo transcript |
|---|---|---|---|---|---|
| man | [serving-clone-designed-man-1.7b.wav](bumblebee/outputs/serving-clone-designed-man-1.7b.wav) | [reference-serving-clone-designed-man-1.7b.wav](bumblebee/outputs/reference-serving-clone-designed-man-1.7b.wav) | 184320, both | 3.0e-5, one 16-bit step | word for word |
| woman | [serving-clone-designed-woman-1.7b.wav](bumblebee/outputs/serving-clone-designed-woman-1.7b.wav) | [reference-serving-clone-designed-woman-1.7b.wav](bumblebee/outputs/reference-serving-clone-designed-woman-1.7b.wav) | 151680, both | 3.0e-5, one 16-bit step | word for word |

The script reads the WAV files through ffmpeg, which is also how a caller can resample a recording to 24 kHz.

## Speed on the GPU

[`emlx_1_7b.exs`](bumblebee/emlx_1_7b.exs) repeats the greedy run on EMLX ([`results-emlx-1.7b.md`](bumblebee/outputs/results-emlx-1.7b.md)):

| Type | MLX_ENABLE_TF32 | Frames identical | Per frame | Speed |
|---|---|---|---|---|
| float32 | 0 | all 399 | 83.5 ms | 0.96 times real time |
| bfloat16 | default | none | 47.8 ms | 1.7 times real time |

A frame is 80 ms of audio.
In bfloat16 the first code already differs from float32's, so bfloat16 is judged by what it says instead.

[`speak.exs`](bumblebee/speak.exs) runs the serving with `:compile`, sampling with qwen-tts's defaults (top 50, temperature 0.9, repetition penalty 1.05), in bfloat16 on EMLX ([`speak.md`](bumblebee/outputs/speak.md)):

| Sample | Audio | Time, decoding included |
|---|---|---|
| [pt-narrator](bumblebee/outputs/speak-pt-narrator.wav) | 15.7 s | 10.2 s |
| [en-narrator](bumblebee/outputs/speak-en-narrator.wav) | 7.4 s | 4.9 s |

Whisper large-v3-turbo transcribes both word for word.

[`bench.exs`](bumblebee/bench.exs) times 100 frames after a first run that compiles ([`bench.txt`](bumblebee/outputs/bench.txt)): 46.9 ms per frame greedy and 50.7 ms sampling.
Before generation became one compiled loop, with a loop over frames in Elixir, it took 39.6 ms and 41.9 ms; on EMLX in bfloat16 the compiled loop is about 20% slower, and in float32 about 5% faster.
Drawing random numbers costs about 5 ms a call on EMLX, so each frame draws all its numbers in one call, and samples each code by inverting the cumulative distribution of its processed logits.
qwen-tts in PyTorch on the same GPU samples at about real time.

## Not done

- Decoding more than 300 frames: qwen-tts decodes long speech in chunks of 300 frames with 25 frames of context, and Bumblebee decodes in one pass, which differs from it beyond 300 frames.
- A `:reference` given as `{:file, path}`: the serving takes a tensor at 24 kHz, and Whisper's serving reads files through ffmpeg in a helper of its own, which would have to move to shared code.
- Cloning in batches or with `:compile`: each recording has its own length, so a cloned voice is generated on its own.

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
BUMBLEBEE_PATH=path/to/bumblebee SNAPSHOT=path/to/snapshot elixir bench.exs > outputs/bench.txt
uv run reference_clone.py
uv run design_voice_1_7b.py path/to/snapshot
uv run reference_clone_1_7b.py path/to/base-snapshot
BUMBLEBEE_PATH=path/to/bumblebee SNAPSHOT=path/to/base-snapshot elixir clone_1_7b.exs
uv run reference_serving_clone_1_7b.py path/to/base-snapshot
BUMBLEBEE_PATH=path/to/bumblebee elixir clone_serving.exs
BUMBLEBEE_PATH=path/to/bumblebee elixir serving.exs
```

The other 1.7B scripts read the checkpoint from a local snapshot, so download `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`, and `Qwen/Qwen3-TTS-12Hz-1.7B-Base` for cloning, first with `hf download`; `serving.exs` and `clone_serving.exs` load from the Hub, and need `ffmpeg` to read the audio.
