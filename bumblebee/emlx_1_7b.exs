# Speaks the sentence of outputs/reference-1.7b.json greedily on EMLX, on the GPU, in the type TYPE (f32 or bf16), and reports how many
# frames match the reference and how long generation takes. Appends to outputs/results-emlx-1.7b.md.
# Run with: MLX_ENABLE_TF32=0 TYPE=f32 BUMBLEBEE_PATH=path/to/bumblebee SNAPSHOT=path/to/snapshot elixir emlx_1_7b.exs
Mix.install([
  {:bumblebee, path: System.fetch_env!("BUMBLEBEE_PATH")},
  {:emlx, github: "elixir-nx/emlx", ref: "d5c78ae5", sparse: "emlx"},
  # The versions in ab's mix.lock; EMLX does not build with fine 0.2
  {:nx, "1.0.0", override: true},
  {:fine, "0.1.6", override: true},
  {:jason, "~> 1.4"}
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

reference = __DIR__ |> Path.join("outputs/reference-1.7b.json") |> File.read!() |> Jason.decode!()
snapshot = System.fetch_env!("SNAPSHOT")
type = String.to_atom(System.fetch_env!("TYPE"))

{:ok, talker} = Bumblebee.load_model({:local, snapshot}, type: type)
{:ok, predictor} = Bumblebee.load_model({:local, snapshot}, architecture: :code_predictor, type: type)
{text_ids, codec_ids} = TextToSpeechQwen3TTS.prompt(talker.spec, reference["input_ids"], reference["instruct_ids"], "portuguese")
{:ok, generation_config} = Bumblebee.load_generation_config({:local, snapshot})
generation_config = Bumblebee.configure(generation_config, max_new_tokens: 400, strategy: %{type: :greedy_search})
generate = TextToSpeechQwen3TTS.build_generate(talker.model, predictor.model, talker.spec, generation_config)
generate = Nx.Defn.jit(generate, compiler: Compiler)
params = %{talker: talker.params, code_predictor: predictor.params}

inputs = %{
  "text_ids" => text_ids,
  "codec_ids" => codec_ids,
  "attention_mask" => Nx.broadcast(1, text_ids),
  "seed" => Nx.tensor([0], type: :s64)
}

# MLX is lazy, so the result is read inside the timed function, and the first run compiles
run = fn -> generate.(params, inputs) |> Nx.backend_transfer(Nx.BinaryBackend) end
run.()
{microseconds, %{codes: codes, length: length}} = :timer.tc(run)
num_frames = Nx.to_number(length[0])
codes = Nx.to_list(codes[0][0..(num_frames - 1)])
identical = Enum.zip(codes, reference["codes"]) |> Enum.take_while(fn {a, b} -> a == b end) |> length()
seconds = microseconds / 1.0e6
audio = length(codes) * 1920 / 24_000

line = "| #{type} | #{System.get_env("MLX_ENABLE_TF32", "default")} | first #{identical} of #{length(reference["codes"])} | #{Float.round(seconds, 1)} s for #{Float.round(audio, 1)} s of audio | #{Float.round(seconds * 1000 / length(codes), 1)} ms |\n"
path = Path.join(__DIR__, "outputs/results-emlx-1.7b.md")
unless File.exists?(path), do: File.write!(path, "# Greedy generation on EMLX, GPU, against the float32 reference\n\n| Type | MLX_ENABLE_TF32 | Frames identical | Time | Per frame |\n|---|---|---|---|---|\n")
File.write!(path, line, [:append])
IO.puts(line)
