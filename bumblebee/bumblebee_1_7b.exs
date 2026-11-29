# Speaks the sentence of outputs/reference-1.7b.json greedily with Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign in Bumblebee, in float32,
# and compares the token ids, the codes and the waveform with the reference. Writes outputs/results-1.7b.md and outputs/bumblebee-1.7b.wav.
# Run with: BUMBLEBEE_PATH=path/to/bumblebee SNAPSHOT=path/to/snapshot elixir bumblebee_1_7b.exs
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

reference = __DIR__ |> Path.join("outputs/reference-1.7b.json") |> File.read!() |> Jason.decode!()
snapshot = System.fetch_env!("SNAPSHOT")

# The checkpoint has no tokenizer.json; Qwen3's has the same vocabulary, and the speech tokens are put in by id
{:ok, tokenizer} = Bumblebee.load_tokenizer({:hf, "Qwen/Qwen3-0.6B"})
tokenizer = Bumblebee.configure(tokenizer, add_special_tokens: false)
ids = fn text -> Bumblebee.apply_tokenizer(tokenizer, text)["input_ids"] |> Nx.to_flat_list() end
input_ids = ids.("<|im_start|>assistant\n#{reference["text"]}<|im_end|>\n<|im_start|>assistant\n")
instruct_ids = ids.("<|im_start|>user\n#{reference["instruct"]}<|im_end|>\n")

{:ok, talker} = Bumblebee.load_model({:local, snapshot}, type: :f32)
{:ok, predictor} = Bumblebee.load_model({:local, snapshot}, architecture: :code_predictor, type: :f32)
{:ok, decoder} = Bumblebee.load_model({:local, Path.join(snapshot, "speech_tokenizer")})
spec = talker.spec

{text_ids, codec_ids} = TextToSpeechQwen3TTS.prompt(spec, input_ids, instruct_ids, "portuguese")

# The generation config has qwen-tts's repetition penalty, 1.05
{:ok, generation_config} = Bumblebee.load_generation_config({:local, snapshot})
generation_config = Bumblebee.configure(generation_config, max_new_tokens: 400, strategy: %{type: :greedy_search})
generate = TextToSpeechQwen3TTS.build_generate(talker.model, predictor.model, spec, generation_config)
generate = Nx.Defn.jit(generate, compiler: EXLA)
params = %{talker: talker.params, code_predictor: predictor.params}

inputs = %{
  "text_ids" => text_ids,
  "codec_ids" => codec_ids,
  "attention_mask" => Nx.broadcast(1, text_ids),
  "seed" => Nx.tensor([0], type: :s64)
}

{microseconds, %{codes: codes, length: length}} = :timer.tc(fn -> generate.(params, inputs) end)
num_frames = Nx.to_number(length[0])
codes = Nx.to_list(codes[0][0..(num_frames - 1)])
reference_codes = reference["codes"]

identical_frames =
  Enum.zip(codes, reference_codes) |> Enum.take_while(fn {a, b} -> a == b end) |> length()

# Teacher forcing: the talker reads the reference's frames, and each choice is compared with the reference's next code
frames = Nx.tensor(reference_codes)
{num_frames, num_code_groups} = Nx.shape(frames)
{_, prompt_length} = Nx.shape(text_ids)

forced_text_ids = Nx.concatenate([text_ids, Nx.broadcast(spec.tts_pad_token_id, {1, num_frames})], axis: 1)
forced_codec_ids = Nx.concatenate([codec_ids, Nx.new_axis(frames, 0)], axis: 1)
{_, talker_predict} = Axon.build(talker.model, compiler: EXLA)
talker_outputs = talker_predict.(talker.params, %{"text_ids" => forced_text_ids, "codec_ids" => forced_codec_ids})

first_codes = Nx.to_flat_list(frames[[.., 0]])

talker_choices =
  for index <- 0..(num_frames - 1) do
    logits = talker_outputs.logits[[0, prompt_length - 1 + index]]
    previous = Enum.take(first_codes, index) |> Enum.uniq()

    logits =
      if previous == [] do
        logits
      else
        indices = previous |> Nx.tensor() |> Nx.new_axis(-1)
        scores = Nx.gather(logits, indices)
        scores = Nx.select(Nx.less(scores, 0), Nx.multiply(scores, 1.05), Nx.divide(scores, 1.05))
        Nx.indexed_put(logits, indices, scores)
      end

    iota = Nx.iota({spec.vocab_size})
    eos = Nx.equal(iota, spec.codec_eos_token_id)
    suppressed = iota |> Nx.greater_equal(spec.vocab_size - 1024) |> Nx.logical_and(Nx.logical_not(eos))
    suppressed = if index < 2, do: Nx.logical_or(suppressed, eos), else: suppressed

    suppressed |> Nx.select(Nx.Constants.neg_infinity(), logits) |> Nx.argmax() |> Nx.to_number()
  end

talker_agree = Enum.zip(talker_choices, first_codes) |> Enum.count(fn {a, b} -> a == b end)

hidden_states = talker_outputs.hidden_state[[0, (prompt_length - 1)..(prompt_length + num_frames - 2)//1]]
{_, predictor_predict} = Axon.build(predictor.model, compiler: EXLA)

predictor_logits =
  predictor_predict.(predictor.params, %{
    "hidden_state" => hidden_states,
    "codec_ids" => frames[[.., 0..(num_code_groups - 2)//1]]
  }).logits

predictor_choices = Nx.argmax(predictor_logits, axis: -1)
predictor_agree = predictor_choices |> Nx.equal(frames[[.., 1..-1//1]]) |> Nx.sum() |> Nx.to_number()

{_, decode} = Axon.build(decoder.model, compiler: EXLA)
%{waveform: waveform} = decode.(decoder.params, %{"audio_codes" => Nx.tensor([codes])})
waveform = waveform[0]

%{waveform: reference_decoded} = decode.(decoder.params, %{"audio_codes" => Nx.new_axis(frames, 0)})

waveform_diff =
  reference_decoded[0][0..-1//2000]
  |> Nx.subtract(Nx.tensor(reference["waveform every 2000th sample"]))
  |> Nx.abs()
  |> Nx.reduce_max()
  |> Nx.to_number()

wav = fn samples, rate ->
  data = samples |> Nx.multiply(32767) |> Nx.round() |> Nx.as_type(:s16) |> Nx.to_binary()
  size = byte_size(data)

  <<"RIFF", size + 36::little-32, "WAVE", "fmt ", 16::little-32, 1::little-16, 1::little-16, rate::little-32,
    rate * 2::little-32, 2::little-16, 16::little-16, "data", size::little-32, data::binary>>
end

File.write!(Path.join(__DIR__, "outputs/bumblebee-1.7b.wav"), wav.(waveform, decoder.spec.sample_rate))
audio_seconds = Nx.axis_size(waveform, 0) / decoder.spec.sample_rate

report = """
# Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign in Bumblebee on EXLA against qwen-tts 0.1.1, greedy, float32

| Check | Result |
|---|---|
| prompt token ids | #{if input_ids == reference["input_ids"], do: "identical", else: "DIFFERENT"} |
| instruction token ids | #{if instruct_ids == reference["instruct_ids"], do: "identical", else: "DIFFERENT"} |
| frames generated | #{length(codes)} (reference #{length(reference_codes)}) |
| greedy frames identical | first #{identical_frames} |
| talker's first code, teacher forced | #{talker_agree} of #{num_frames} |
| code predictor's codes, teacher forced | #{predictor_agree} of #{num_frames * (num_code_groups - 1)} |
| waveform of the reference codes, every 2000th sample | max abs difference #{Float.round(waveform_diff, 7)} |
| time to generate on the CPU | #{Float.round(microseconds / 1.0e6, 1)} s for #{Float.round(audio_seconds, 1)} s of audio (reference #{Float.round(reference["seconds to generate"], 1)} s) |
"""

File.write!(Path.join(__DIR__, "outputs/results-1.7b.md"), report)
IO.puts(report)
