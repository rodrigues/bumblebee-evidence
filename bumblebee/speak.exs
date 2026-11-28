# Speaks a Portuguese and an English sentence with sampling, as qwen-tts does by default, in bfloat16 on EMLX, entirely in Bumblebee,
# and writes outputs/speak-*.wav with the generation time in outputs/speak.md.
# Run with: BUMBLEBEE_PATH=path/to/bumblebee SNAPSHOT=path/to/snapshot elixir speak.exs
Mix.install([
  {:bumblebee, path: System.fetch_env!("BUMBLEBEE_PATH")},
  {:emlx, github: "elixir-nx/emlx", ref: "d5c78ae5", sparse: "emlx"},
  # The versions in ab's mix.lock; EMLX does not build with fine 0.2
  {:nx, "1.0.0", override: true},
  {:fine, "0.1.6", override: true}
])

defmodule Compiler do
  # EMLX refuses the :batch_keys option Nx passes, as in ab's own compiler
  @behaviour Nx.Defn.Compiler
  def __jit__(key, vars, fun, args, opts), do: EMLX.__jit__(key, vars, fun, args, Keyword.delete(opts, :batch_keys))
  def __compile__(key, vars, fun, opts), do: EMLX.__compile__(key, vars, fun, Keyword.delete(opts, :batch_keys))
  def __partitions_options__(opts), do: EMLX.__partitions_options__(opts)
  def __to_backend__(opts), do: EMLX.__to_backend__(opts)
end

Nx.global_default_backend({EMLX.Backend, device: :gpu})
alias Bumblebee.Audio.TextToSpeechQwen3TTS
snapshot = System.fetch_env!("SNAPSHOT")

{:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "Qwen/Qwen3-0.6B"})
tokenizer = Bumblebee.configure(tokenizer, add_special_tokens: false)
ids = fn text -> Bumblebee.apply_tokenizer(tokenizer, text)["input_ids"] |> Nx.to_flat_list() end

{:ok, talker} = Bumblebee.load_model({:local, snapshot}, type: :bf16)
{:ok, predictor} = Bumblebee.load_model({:local, snapshot}, architecture: :code_predictor, type: :bf16)
{:ok, decoder} = Bumblebee.load_model({:local, Path.join(snapshot, "speech_tokenizer")})
{_, decode} = Axon.build(decoder.model, compiler: Compiler)

wav = fn samples, rate ->
  data = samples |> Nx.multiply(32767) |> Nx.round() |> Nx.as_type(:s16) |> Nx.to_binary()
  size = byte_size(data)

  <<"RIFF", size + 36::little-32, "WAVE", "fmt ", 16::little-32, 1::little-16, 1::little-16, rate::little-32,
    rate * 2::little-32, 2::little-16, 16::little-16, "data", size::little-32, data::binary>>
end

samples = [
  {"pt-narrator", "portuguese",
   "Uma noite destas, vindo da cidade para o Engenho Novo, encontrei no trem da Central um rapaz aqui do bairro, que eu conheço de vista e de chapéu.",
   "Narrador masculino brasileiro, voz grave e calma, sotaque carioca, lendo um romance em voz alta."},
  {"en-narrator", "english",
   "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife.",
   "A warm, clear British narrator, middle-aged woman, reading a novel aloud."}
]

# Compiles the models before timing
{text_ids, codec_ids} = TextToSpeechQwen3TTS.prompt(talker.spec, ids.("<|im_start|>assistant\nOi.<|im_end|>\n<|im_start|>assistant\n"), nil, "portuguese")
TextToSpeechQwen3TTS.generate(talker, predictor, text_ids, codec_ids, max_new_tokens: 2, compiler: Compiler)

rows =
  for {name, language, text, instruct} <- samples do
    input_ids = ids.("<|im_start|>assistant\n#{text}<|im_end|>\n<|im_start|>assistant\n")
    instruct_ids = ids.("<|im_start|>user\n#{instruct}<|im_end|>\n")
    {text_ids, codec_ids} = TextToSpeechQwen3TTS.prompt(talker.spec, input_ids, instruct_ids, language)

    {microseconds, codes} =
      :timer.tc(fn ->
        TextToSpeechQwen3TTS.generate(talker, predictor, text_ids, codec_ids, max_new_tokens: 600, seed: 0, compiler: Compiler)
      end)

    {decode_microseconds, %{waveform: waveform}} =
      :timer.tc(fn -> decode.(decoder.params, %{"audio_codes" => Nx.new_axis(codes, 0)}) end)

    File.write!(Path.join(__DIR__, "outputs/speak-#{name}.wav"), wav.(waveform[0], decoder.spec.sample_rate))
    {frames, _} = Nx.shape(codes)
    "| #{name} | #{Float.round(frames * 1920 / 24_000, 1)} s | #{Float.round(microseconds / 1.0e6, 1)} s | #{Float.round(decode_microseconds / 1.0e6, 1)} s |"
  end

report = """
# Sampling in bfloat16 on EMLX, GPU

| Sample | Audio | Generation | Decoding |
|---|---|---|---|
#{Enum.join(rows, "\n")}
"""

File.write!(Path.join(__DIR__, "outputs/speak.md"), report)
IO.puts(report)
