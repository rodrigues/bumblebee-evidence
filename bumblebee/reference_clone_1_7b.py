# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==4.57.3", "accelerate==1.12.0", "librosa", "soundfile", "einops", "sox", "onnxruntime", "torchaudio", "qwen-tts==0.1.1"]
# ///
# Clones the voices of inputs/designed-man.wav and inputs/designed-woman.wav, clips designed with Qwen3-TTS VoiceDesign, with Qwen/Qwen3-TTS-12Hz-1.7B-Base in float32 on the CPU:
# from the speaker embedding alone, and fully, each speaking the same sentence greedily.
# Records each clip's samples in outputs/designed-*.f32, its embedding and codes, the token ids and the generated codes in outputs/reference-clone-1.7b.json, and the clones as outputs/reference-clone-*-1.7b.wav.
# Run with: uv run reference_clone_1_7b.py path/to/snapshot
import json, os, sys, time, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

here = os.path.dirname(os.path.abspath(__file__))
tts = Qwen3TTSModel.from_pretrained(sys.argv[1], device_map="cpu", dtype=torch.float32)

voices = {
    "designed-man": "I been riding the freights a long time now. Ain't no hurry in it. The country goes by slow when you let it.",
    "designed-woman": "Honey, I've run this diner thirty-one years. You want the special, you get the special. You want a menu, you can read the wall.",
}
text = "I wasn't on the flatboard before the truck roared off; I lurched, a rider grabbed me, and I sat down."
input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])[0]

reference = {}
for voice, transcript in voices.items():
    audio, rate = sf.read(os.path.join(here, "inputs", f"{voice}.wav"), dtype="float32")
    assert rate == 24000
    audio.tofile(os.path.join(here, "outputs", f"{voice}.f32"))

    items = tts.create_voice_clone_prompt(ref_audio=(audio, rate), ref_text=transcript)
    embedding = items[0].ref_spk_embedding
    ref_codes = items[0].ref_code
    ref_ids = tts._tokenize_texts([tts._build_ref_text(transcript)])[0]

    def clone(x_vector_only):
        prompt = {"ref_code": [None if x_vector_only else ref_codes], "ref_spk_embedding": [embedding], "x_vector_only_mode": [x_vector_only], "icl_mode": [not x_vector_only]}
        start = time.time()
        with torch.no_grad():
            codes, _ = tts.model.generate(
                input_ids=[input_ids], ref_ids=[None if x_vector_only else ref_ids], voice_clone_prompt=prompt, languages=["english"], non_streaming_mode=False,
                max_new_tokens=400, do_sample=False, subtalker_dosample=False, repetition_penalty=1.05,
            )
        return codes[0], time.time() - start

    x_vector_codes, x_vector_seconds = clone(True)
    icl_codes, icl_seconds = clone(False)

    for way, codes in [("embedding", x_vector_codes), ("full", icl_codes)]:
        with torch.no_grad():
            wavs, wav_rate = tts.model.speech_tokenizer.decode([{"audio_codes": codes}])
        sf.write(os.path.join(here, "outputs", f"reference-clone-{voice}-{way}-1.7b.wav"), wavs[0], wav_rate)

    reference[voice] = {
        "transcript": transcript,
        "text": text,
        "speaker_embedding": embedding.tolist(),
        "ref codes": ref_codes.tolist(),
        "input_ids": input_ids[0].tolist(),
        "ref_ids": ref_ids[0].tolist(),
        "x-vector codes": x_vector_codes.tolist(),
        "icl codes": icl_codes.tolist(),
        "seconds to generate": {"x-vector": x_vector_seconds, "icl": icl_seconds},
    }
    print(voice, len(ref_codes), "reference frames;", len(x_vector_codes), "x-vector frames in", round(x_vector_seconds, 1), "s;", len(icl_codes), "icl frames in", round(icl_seconds, 1), "s")

with open(os.path.join(here, "outputs", "reference-clone-1.7b.json"), "w") as f:
    json.dump(reference, f)
