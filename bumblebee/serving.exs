# Speaks a sentence through Bumblebee.Audio.text_to_speech_qwen3_tts/6, as its documentation does, sampling from seed 0 in float32 on EXLA,
# and transcribes the result with Bumblebee.Audio.speech_to_text_whisper/5 and openai/whisper-large-v3-turbo, which reads the file through ffmpeg.
# Writes outputs/serving.wav and outputs/serving.md.
# Run with: BUMBLEBEE_PATH=path/to/bumblebee elixir serving.exs
Mix.install([
  {:bumblebee, path: System.fetch_env!("BUMBLEBEE_PATH")},
  {:exla, "1.0.0"},
  # EXLA 1.0.0 does not build with fine 0.2
  {:fine, "0.1.6", override: true},
  # Nx 1.1.0 and EXLA 1.0.0 disagree on buffer donation; Bumblebee's mix.lock has Nx 1.0.0
  {:nx, "1.0.0", override: true}
])

Nx.global_default_backend(EXLA.Backend)

repository_id = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"

{:ok, talker} = Bumblebee.load_model({:hf, repository_id})
{:ok, code_predictor} = Bumblebee.load_model({:hf, repository_id}, architecture: :code_predictor)
{:ok, decoder} = Bumblebee.load_model({:hf, repository_id, subdir: "speech_tokenizer"})
{:ok, generation_config} = Bumblebee.load_generation_config({:hf, repository_id})
{:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "Qwen/Qwen3-0.6B"})

serving =
  Bumblebee.Audio.text_to_speech_qwen3_tts(
    talker,
    code_predictor,
    decoder,
    tokenizer,
    generation_config,
    defn_options: [compiler: EXLA]
  )

text = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife."
instruct = "A warm, clear British narrator, middle-aged woman, reading a novel aloud."

{microseconds, output} =
  :timer.tc(fn ->
    Nx.Serving.run(serving, %{text: text, instruct: instruct, language: "english", seed: 0})
  end)

%{audio: audio, sampling_rate: rate} = output
data = audio |> Nx.multiply(32767) |> Nx.round() |> Nx.as_type(:s16) |> Nx.to_binary()
size = byte_size(data)

wav =
  <<"RIFF", size + 36::little-32, "WAVE", "fmt ", 16::little-32, 1::little-16, 1::little-16, rate::little-32,
    rate * 2::little-32, 2::little-16, 16::little-16, "data", size::little-32, data::binary>>

wav_path = Path.join(__DIR__, "outputs/serving.wav")
File.write!(wav_path, wav)

whisper_id = "openai/whisper-large-v3-turbo"
{:ok, whisper} = Bumblebee.load_model({:hf, whisper_id})
{:ok, featurizer} = Bumblebee.load_featurizer({:hf, whisper_id})
{:ok, whisper_tokenizer} = Bumblebee.load_tokenizer({:hf, whisper_id})
{:ok, whisper_config} = Bumblebee.load_generation_config({:hf, whisper_id})

transcription =
  Bumblebee.Audio.speech_to_text_whisper(whisper, featurizer, whisper_tokenizer, whisper_config,
    language: "en",
    defn_options: [compiler: EXLA]
  )

transcript = Nx.Serving.run(transcription, {:file, wav_path}).chunks |> Enum.map_join(& &1.text) |> String.trim()

audio_seconds = Float.round(Nx.size(audio) / rate, 1)
seconds = Float.round(microseconds / 1.0e6, 1)

report = """
# Bumblebee.Audio.text_to_speech_qwen3_tts/6, Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign, sampling from seed 0, float32 on EXLA, CPU

| Check | Result |
|---|---|
| text | #{text} |
| audio | #{audio_seconds} s at #{rate} Hz |
| time, compiling included | #{seconds} s |
| Whisper large-v3-turbo transcript | #{transcript} |
"""

File.write!(Path.join(__DIR__, "outputs/serving.md"), report)
IO.puts(report)
