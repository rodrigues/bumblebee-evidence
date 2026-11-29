# Times generation of the Dom Casmurro sentence in bfloat16 on EMLX, greedy and sampling, after a first run that compiles,
# and prints the time per frame. Compares versions of the branch when run with different BUMBLEBEE_PATH.
# Run with: BUMBLEBEE_PATH=path/to/bumblebee SNAPSHOT=path/to/snapshot elixir bench.exs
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

{:ok, talker} = Bumblebee.load_model({:local, snapshot}, type: :bf16)
{:ok, predictor} = Bumblebee.load_model({:local, snapshot}, architecture: :code_predictor, type: :bf16)
{text_ids, codec_ids} = TextToSpeechQwen3TTS.prompt(talker.spec, reference["input_ids"], reference["instruct_ids"], "portuguese")

{:ok, generation_config} = Bumblebee.load_generation_config({:local, snapshot})
params = %{talker: talker.params, code_predictor: predictor.params}

inputs = %{
  "text_ids" => text_ids,
  "codec_ids" => codec_ids,
  "attention_mask" => Nx.broadcast(1, text_ids),
  "seed" => Nx.tensor([0], type: :s64)
}

# The generation config has qwen-tts's sampling defaults: top 50, temperature 0.9, repetition penalty 1.05
for strategy <- [%{type: :greedy_search}, %{type: :multinomial_sampling, top_k: 50}] do
  config = Bumblebee.configure(generation_config, max_new_tokens: 100, strategy: strategy)
  generate = TextToSpeechQwen3TTS.build_generate(talker.model, predictor.model, talker.spec, config)
  generate = Nx.Defn.jit(generate, compiler: Compiler)
  # MLX is lazy, so the result is read inside the timed function
  run = fn -> generate.(params, inputs) |> Nx.backend_transfer(Nx.BinaryBackend) end
  run.()
  {microseconds, %{length: length}} = :timer.tc(run)
  frames = Nx.to_number(length[0])
  IO.puts("#{inspect(strategy)}: #{frames} frames, #{Float.round(microseconds / 1000 / frames, 1)} ms per frame")
end
