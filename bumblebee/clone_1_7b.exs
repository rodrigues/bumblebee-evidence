# Clones the voices of inputs/designed-man.wav and inputs/designed-woman.wav with Qwen/Qwen3-TTS-12Hz-1.7B-Base in Bumblebee, in float32, as reference_clone_1_7b.py does with qwen-tts,
# and compares the speaker embedding, the clip's codes, the token ids and the greedy codes of both ways of cloning. Writes outputs/results-clone-1.7b.md, and Bumblebee's clones as outputs/clone-*-1.7b.wav.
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

references = __DIR__ |> Path.join("outputs/reference-clone-1.7b.json") |> File.read!() |> Jason.decode!()
snapshot = System.fetch_env!("SNAPSHOT")

{:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "Qwen/Qwen3-0.6B"})
tokenizer = Bumblebee.configure(tokenizer, add_special_tokens: false)
ids = fn text -> Bumblebee.apply_tokenizer(tokenizer, text)["input_ids"] |> Nx.to_flat_list() end

{:ok, talker} = Bumblebee.load_model({:local, snapshot}, type: :f32)
{:ok, predictor} = Bumblebee.load_model({:local, snapshot}, architecture: :code_predictor, type: :f32)
{:ok, speaker_encoder} = Bumblebee.load_model({:local, snapshot}, architecture: :speaker_encoder, type: :f32)
{:ok, encoder} = Bumblebee.load_model({:local, Path.join(snapshot, "speech_tokenizer")}, architecture: :encoder)
{:ok, decoder} = Bumblebee.load_model({:local, Path.join(snapshot, "speech_tokenizer")})

featurizer = Bumblebee.configure(Bumblebee.Audio.Qwen3TTSFeaturizer)
{_, speaker_predict} = Axon.build(speaker_encoder.model, compiler: EXLA)
{_, encode} = Axon.build(encoder.model, compiler: EXLA)
{_, decode} = Axon.build(decoder.model, compiler: EXLA)

identical = fn codes, reference_codes ->
  Enum.zip(codes, reference_codes) |> Enum.take_while(fn {a, b} -> a == b end) |> length()
end

# The generation config has qwen-tts's repetition penalty, 1.05
{:ok, generation_config} = Bumblebee.load_generation_config({:local, snapshot})
generation_config = Bumblebee.configure(generation_config, max_new_tokens: 400, strategy: %{type: :greedy_search})
generate = TextToSpeechQwen3TTS.build_generate(talker.model, predictor.model, talker.spec, generation_config)
generate = Nx.Defn.jit(generate, compiler: EXLA)
params = %{talker: talker.params, code_predictor: predictor.params}

run = fn prompt ->
  {microseconds, %{codes: codes, length: length}} =
    :timer.tc(fn -> generate.(params, TextToSpeechQwen3TTS.batch_inputs([prompt], [0])) end)

  num_frames = Nx.to_number(length[0])
  {Nx.to_list(codes[0][0..(num_frames - 1)]), microseconds / 1.0e6}
end

wav = fn samples, rate ->
  data = samples |> Nx.multiply(32767) |> Nx.round() |> Nx.as_type(:s16) |> Nx.to_binary()
  size = byte_size(data)

  <<"RIFF", size + 36::little-32, "WAVE", "fmt ", 16::little-32, 1::little-16, 1::little-16, rate::little-32,
    rate * 2::little-32, 2::little-16, 16::little-16, "data", size::little-32, data::binary>>
end

row = fn name, {codes, seconds}, reference_codes ->
  "| #{name} | #{length(codes)} (reference #{length(reference_codes)}) | first #{identical.(codes, reference_codes)} | #{Float.round(seconds, 1)} s |"
end

sections =
  for {voice, reference} <- references do
    audio = __DIR__ |> Path.join("outputs/#{voice}.f32") |> File.read!() |> Nx.from_binary(:f32)
    clip_seconds = Float.round(Nx.size(audio) / 24_000, 1)
    input_ids = ids.("<|im_start|>assistant\n#{reference["text"]}<|im_end|>\n<|im_start|>assistant\n")
    ref_ids = ids.("<|im_start|>assistant\n#{reference["transcript"]}<|im_end|>\n")

    features = Bumblebee.apply_featurizer(featurizer, audio)
    embedding = speaker_predict.(speaker_encoder.params, features).speaker_embedding[0]
    reference_embedding = Nx.tensor(reference["speaker_embedding"])
    embedding_diff = embedding |> Nx.subtract(reference_embedding) |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()
    embedding_scale = reference_embedding |> Nx.abs() |> Nx.reduce_max() |> Nx.to_number()

    ref_codes = encode.(encoder.params, %{"waveform" => Nx.new_axis(audio, 0)}).audio_codes[0]
    reference_ref_codes = Nx.tensor(reference["ref codes"])
    codes_agree = ref_codes |> Nx.equal(reference_ref_codes) |> Nx.sum() |> Nx.to_number()
    {num_ref_frames, num_code_groups} = Nx.shape(reference_ref_codes)

    # Each way of cloning from Bumblebee's own embedding and codes, and from qwen-tts's, which isolates generation from the encoders
    x_vector = run.(TextToSpeechQwen3TTS.clone_prompt(talker.spec, input_ids, "english", embedding))
    icl = run.(TextToSpeechQwen3TTS.clone_prompt(talker.spec, input_ids, "english", embedding, reference: {ref_ids, ref_codes}))

    icl_from_reference =
      run.(
        TextToSpeechQwen3TTS.clone_prompt(talker.spec, input_ids, "english", reference_embedding,
          reference: {ref_ids, reference_ref_codes}
        )
      )

    for {way, {codes, _}} <- [{"embedding", x_vector}, {"full", icl}] do
      %{waveform: waveform} = decode.(decoder.params, %{"audio_codes" => Nx.tensor([codes])})
      File.write!(Path.join(__DIR__, "outputs/clone-#{voice}-#{way}-1.7b.wav"), wav.(waveform[0], decoder.spec.sample_rate))
    end

    seconds = reference["seconds to generate"]
    x_vector_seconds = Float.round(seconds["x-vector"], 1)
    icl_seconds = Float.round(seconds["icl"], 1)

    """
    ## #{voice}, a #{clip_seconds} s clip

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

    qwen-tts took #{x_vector_seconds} s and #{icl_seconds} s.
    """
  end

report = """
# Qwen/Qwen3-TTS-12Hz-1.7B-Base in Bumblebee on EXLA against qwen-tts 0.1.1, cloning, greedy, float32

#{Enum.join(sections, "\n")}\
"""

File.write!(Path.join(__DIR__, "outputs/results-clone-1.7b.md"), report)
IO.puts(report)
