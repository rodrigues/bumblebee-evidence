# Clones each voice in inputs/ fully through Bumblebee.Audio.text_to_speech_qwen3_tts/6, as its documentation does, greedily in float32 on EXLA,
# compares the audio with qwen-tts's generate_voice_clone from reference_serving_clone_1_7b.py, and transcribes it with Bumblebee's Whisper serving.
# Reads the WAV files through ffmpeg. Writes outputs/serving-clone-*-1.7b.wav and outputs/serving-clone.md.
# Run after reference_serving_clone_1_7b.py, with: BUMBLEBEE_PATH=path/to/bumblebee elixir clone_serving.exs
Mix.install([
  {:bumblebee, path: System.fetch_env!("BUMBLEBEE_PATH")},
  {:exla, "1.0.0"},
  # EXLA 1.0.0 does not build with fine 0.2
  {:fine, "0.1.6", override: true},
  # Nx 1.1.0 and EXLA 1.0.0 disagree on buffer donation; Bumblebee's mix.lock has Nx 1.0.0
  {:nx, "1.0.0", override: true}
])

Nx.global_default_backend(EXLA.Backend)

repository_id = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

{:ok, talker} = Bumblebee.load_model({:hf, repository_id})
{:ok, code_predictor} = Bumblebee.load_model({:hf, repository_id}, architecture: :code_predictor)
{:ok, speaker_encoder} = Bumblebee.load_model({:hf, repository_id}, architecture: :speaker_encoder)
{:ok, decoder} = Bumblebee.load_model({:hf, repository_id, subdir: "speech_tokenizer"})

{:ok, encoder} =
  Bumblebee.load_model({:hf, repository_id, subdir: "speech_tokenizer"}, architecture: :encoder)

{:ok, generation_config} = Bumblebee.load_generation_config({:hf, repository_id})
generation_config = Bumblebee.configure(generation_config, strategy: %{type: :greedy_search}, max_new_tokens: 400)
{:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "Qwen/Qwen3-0.6B"})
featurizer = Bumblebee.configure(Bumblebee.Audio.Qwen3TTSFeaturizer)

serving =
  Bumblebee.Audio.text_to_speech_qwen3_tts(
    talker,
    code_predictor,
    decoder,
    tokenizer,
    generation_config,
    speaker_encoder: speaker_encoder,
    speaker_encoder_featurizer: featurizer,
    encoder: encoder,
    defn_options: [compiler: EXLA]
  )

read_wav = fn path ->
  {data, 0} = System.cmd("ffmpeg", ~w[-i #{path} -ac 1 -ar 24000 -f f32le -hide_banner -loglevel quiet pipe:1])
  Nx.from_binary(data, :f32)
end

write_wav = fn path, samples, rate ->
  data = samples |> Nx.multiply(32767) |> Nx.round() |> Nx.as_type(:s16) |> Nx.to_binary()
  size = byte_size(data)

  wav =
    <<"RIFF", size + 36::little-32, "WAVE", "fmt ", 16::little-32, 1::little-16, 1::little-16, rate::little-32,
      rate * 2::little-32, 2::little-16, 16::little-16, "data", size::little-32, data::binary>>

  File.write!(path, wav)
end

whisper_id = "openai/whisper-large-v3-turbo"
{:ok, whisper} = Bumblebee.load_model({:hf, whisper_id})
{:ok, whisper_featurizer} = Bumblebee.load_featurizer({:hf, whisper_id})
{:ok, whisper_tokenizer} = Bumblebee.load_tokenizer({:hf, whisper_id})
{:ok, whisper_config} = Bumblebee.load_generation_config({:hf, whisper_id})

transcription =
  Bumblebee.Audio.speech_to_text_whisper(whisper, whisper_featurizer, whisper_tokenizer, whisper_config,
    language: "en",
    defn_options: [compiler: EXLA]
  )

voices = [
  {"designed-man", "I been riding the freights a long time now. Ain't no hurry in it. The country goes by slow when you let it."},
  {"designed-woman", "Honey, I've run this diner thirty-one years. You want the special, you get the special. You want a menu, you can read the wall."}
]

text = "I wasn't on the flatboard before the truck roared off; I lurched, a rider grabbed me, and I sat down."

rows =
  for {voice, transcript} <- voices do
    recording = read_wav.(Path.join(__DIR__, "inputs/#{voice}.wav"))

    {microseconds, %{audio: audio, sampling_rate: rate}} =
      :timer.tc(fn ->
        Nx.Serving.run(serving, %{text: text, reference: %{audio: recording, text: transcript}, language: "english"})
      end)

    wav_path = Path.join(__DIR__, "outputs/serving-clone-#{voice}-1.7b.wav")
    write_wav.(wav_path, audio, rate)

    reference = read_wav.(Path.join(__DIR__, "outputs/reference-serving-clone-#{voice}-1.7b.wav"))
    {num_samples} = Nx.shape(audio)
    {num_reference_samples} = Nx.shape(reference)
    shared = min(num_samples, num_reference_samples)
    diff = audio[0..(shared - 1)] |> Nx.subtract(reference[0..(shared - 1)]) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

    heard = Nx.Serving.run(transcription, {:file, wav_path}).chunks |> Enum.map_join(& &1.text) |> String.trim()
    seconds = Float.round(microseconds / 1.0e6, 1)
    max_diff = Float.round(diff, 5)

    "| #{voice} | #{num_samples} (reference #{num_reference_samples}) | #{max_diff} | #{seconds} s | #{heard} |"
  end

report = """
# Bumblebee.Audio.text_to_speech_qwen3_tts/6 cloning fully, Qwen/Qwen3-TTS-12Hz-1.7B-Base, greedy, float32 on EXLA, CPU, against qwen-tts 0.1.1's generate_voice_clone

Text: #{text}

| Voice | Samples | Max abs difference to qwen-tts | Time, compiling included | Whisper large-v3-turbo transcript |
|---|---|---|---|---|
#{Enum.join(rows, "\n")}
"""

File.write!(Path.join(__DIR__, "outputs/serving-clone.md"), report)
IO.puts(report)
