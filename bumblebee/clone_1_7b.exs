# Clones the voice of inputs/designed-voice.wav with Qwen/Qwen3-TTS-12Hz-1.7B-Base in Bumblebee, in float32, as reference_clone_1_7b.py does with qwen-tts,
# and compares the speaker embedding, the clip's codes, the token ids and the greedy codes of both ways of cloning. Writes outputs/results-clone-1.7b.md.
# Run after reference_clone_1_7b.py, with: BUMBLEBEE_PATH=path/to/bumblebee SNAPSHOT=path/to/snapshot elixir clone_1_7b.exs
Mix.install([
  {:bumblebee, path: System.fetch_env!("BUMBLEBEE_PATH")},
  {:exla, "1.0.0"},
  # EXLA 1.0.0 does not build with fine 0.2
  {:fine, "0.1.6", override: true},
  # Nx 1.1.0 and EXLA 1.0.0 disagree on buffer donation; Bumblebee's mix.lock has Nx 1.0.0
  {:nx, "1.0.0", override: true},
  {:jason, "~> 1.4"}
])

Nx.global_default_backend(EXLA.Backend)
alias Bumblebee.Audio.TextToSpeechQwen3TTS

reference = __DIR__ |> Path.join("outputs/reference-clone-1.7b.json") |> File.read!() |> Jason.decode!()
snapshot = System.fetch_env!("SNAPSHOT")
audio = __DIR__ |> Path.join("outputs/designed-voice.f32") |> File.read!() |> Nx.from_binary(:f32)

{:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "Qwen/Qwen3-0.6B"})
tokenizer = Bumblebee.configure(tokenizer, add_special_tokens: false)
ids = fn text -> Bumblebee.apply_tokenizer(tokenizer, text)["input_ids"] |> Nx.to_flat_list() end
input_ids = ids.("<|im_start|>assistant\n#{reference["text"]}<|im_end|>\n<|im_start|>assistant\n")
ref_ids = ids.("<|im_start|>assistant\n#{reference["transcript"]}<|im_end|>\n")

{:ok, talker} = Bumblebee.load_model({:local, snapshot}, type: :f32)
{:ok, predictor} = Bumblebee.load_model({:local, snapshot}, architecture: :code_predictor, type: :f32)
{:ok, speaker_encoder} = Bumblebee.load_model({:local, snapshot}, architecture: :speaker_encoder, type: :f32)
{:ok, encoder} = Bumblebee.load_model({:local, Path.join(snapshot, "speech_tokenizer")}, architecture: :encoder)

featurizer = Bumblebee.configure(Bumblebee.Audio.Qwen3TTSFeaturizer)
features = Bumblebee.apply_featurizer(featurizer, audio)
{_, speaker_predict} = Axon.build(speaker_encoder.model, compiler: EXLA)
embedding = speaker_predict.(speaker_encoder.params, features).speaker_embedding[0]

reference_embedding = Nx.tensor(reference["speaker_embedding"])
embedding_diff = embedding |> Nx.subtract(reference_embedding) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
embedding_scale = reference_embedding |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

{_, encode} = Axon.build(encoder.model, compiler: EXLA)
ref_codes = encode.(encoder.params, %{"waveform" => Nx.new_axis(audio, 0)}).audio_codes[0]
reference_ref_codes = Nx.tensor(reference["ref codes"])
codes_agree = ref_codes |> Nx.equal(reference_ref_codes) |> Nx.sum() |> Nx.to_number()
{num_ref_frames, num_code_groups} = Nx.shape(reference_ref_codes)

identical = fn codes, reference_codes ->
  Enum.zip(codes, reference_codes) |> Enum.take_while(fn {a, b} -> a == b end) |> length()
end

run = fn prompt ->
  {microseconds, codes} =
    :timer.tc(fn ->
      TextToSpeechQwen3TTS.generate(talker, predictor, prompt, max_new_tokens: 400, strategy: :greedy, compiler: EXLA)
    end)

  {Nx.to_list(codes), microseconds / 1.0e6}
end

# Each way of cloning from Bumblebee's own embedding and codes, and from qwen-tts's, which isolates generation from the encoders
x_vector = run.(TextToSpeechQwen3TTS.clone_prompt(talker.spec, input_ids, "english", embedding))
icl = run.(TextToSpeechQwen3TTS.clone_prompt(talker.spec, input_ids, "english", embedding, reference: {ref_ids, ref_codes}))

icl_from_reference =
  run.(
    TextToSpeechQwen3TTS.clone_prompt(talker.spec, input_ids, "english", reference_embedding,
      reference: {ref_ids, reference_ref_codes}
    )
  )

row = fn name, {codes, seconds}, reference_codes ->
  "| #{name} | #{length(codes)} (reference #{length(reference_codes)}) | first #{identical.(codes, reference_codes)} | #{Float.round(seconds, 1)} s |"
end

report = """
# Qwen/Qwen3-TTS-12Hz-1.7B-Base in Bumblebee on EXLA against qwen-tts 0.1.1, cloning a 10.6 s clip, greedy, float32

| Check | Result |
|---|---|
| prompt token ids | #{if input_ids == reference["input_ids"], do: "identical", else: "DIFFERENT"} |
| transcript token ids | #{if ref_ids == reference["ref_ids"], do: "identical", else: "DIFFERENT"} |
| speaker embedding | max abs difference #{Float.round(embedding_diff, 6)}, with values up to #{Float.round(embedding_scale, 2)} |
| the clip's codes | #{codes_agree} of #{num_ref_frames * num_code_groups} identical, #{num_ref_frames} frames |

| Greedy generation | Frames | Identical frames | Time on the CPU |
|---|---|---|---|
#{row.("from the speaker embedding alone", x_vector, reference["x-vector codes"])}
#{row.("fully", icl, reference["icl codes"])}
#{row.("fully, from qwen-tts's embedding and codes", icl_from_reference, reference["icl codes"])}

qwen-tts took #{Float.round(reference["seconds to generate"]["x-vector"], 1)} s and #{Float.round(reference["seconds to generate"]["icl"], 1)} s.
"""

File.write!(Path.join(__DIR__, "outputs/results-clone-1.7b.md"), report)
IO.puts(report)
