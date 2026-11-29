# Speaks a Portuguese and an English sentence through Bumblebee.Audio.text_to_speech_qwen3_tts/6, compiled with :compile, sampling as qwen-tts does by default, in bfloat16 on EMLX,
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
snapshot = System.fetch_env!("SNAPSHOT")

{:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "Qwen/Qwen3-0.6B"})
{:ok, talker} = Bumblebee.load_model({:local, snapshot}, type: :bf16)
{:ok, predictor} = Bumblebee.load_model({:local, snapshot}, architecture: :code_predictor, type: :bf16)
{:ok, decoder} = Bumblebee.load_model({:local, Path.join(snapshot, "speech_tokenizer")})

# The generation config has qwen-tts's sampling defaults: top 50, temperature 0.9, repetition penalty 1.05
{:ok, generation_config} = Bumblebee.load_generation_config({:local, snapshot})
generation_config = Bumblebee.configure(generation_config, max_new_tokens: 600)

serving =
  Bumblebee.Audio.text_to_speech_qwen3_tts(talker, predictor, decoder, tokenizer, generation_config,
    compile: [batch_size: 1, sequence_length: 128],
    defn_options: [compiler: Compiler]
  )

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

# Compiles generation before timing
Nx.Serving.run(serving, %{text: "Oi.", language: "portuguese", seed: 0})

rows =
  for {name, language, text, instruct} <- samples do
    input = %{text: text, instruct: instruct, language: language, seed: 0}
    {microseconds, %{audio: audio, sampling_rate: rate}} = :timer.tc(fn -> Nx.Serving.run(serving, input) end)
    File.write!(Path.join(__DIR__, "outputs/speak-#{name}.wav"), wav.(audio, rate))
    "| #{name} | #{Float.round(Nx.size(audio) / rate, 1)} s | #{Float.round(microseconds / 1.0e6, 1)} s |"
  end

report = """
# Sampling from seed 0 through the serving, compiled for prompts of up to 128 tokens, in bfloat16 on EMLX, GPU

| Sample | Audio | Time, decoding included |
|---|---|---|
#{Enum.join(rows, "\n")}
"""

File.write!(Path.join(__DIR__, "outputs/speak.md"), report)
IO.puts(report)
