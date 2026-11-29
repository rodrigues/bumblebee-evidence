# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==4.57.3", "accelerate==1.12.0", "librosa", "soundfile", "einops", "sox", "onnxruntime", "torchaudio", "qwen-tts==0.1.1"]
# ///
# Clones each voice in inputs/ fully with qwen-tts's own generate_voice_clone, greedily in float32 on the CPU, as clone_serving.exs does with Bumblebee's serving:
# it decodes the recording's codes and the generated ones together and cuts the recording's part off.
# Writes outputs/reference-serving-clone-*-1.7b.wav.
# Run with: uv run reference_serving_clone_1_7b.py path/to/base-snapshot
import os, sys, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

here = os.path.dirname(os.path.abspath(__file__))
tts = Qwen3TTSModel.from_pretrained(sys.argv[1], device_map="cpu", dtype=torch.float32)

voices = {
    "designed-man": "I been riding the freights a long time now. Ain't no hurry in it. The country goes by slow when you let it.",
    "designed-woman": "Honey, I've run this diner thirty-one years. You want the special, you get the special. You want a menu, you can read the wall.",
}
text = "I wasn't on the flatboard before the truck roared off; I lurched, a rider grabbed me, and I sat down."

for voice, transcript in voices.items():
    audio, rate = sf.read(os.path.join(here, "inputs", f"{voice}.wav"), dtype="float32")
    assert rate == 24000
    wavs, wav_rate = tts.generate_voice_clone(
        text=text, language="english", ref_audio=(audio, rate), ref_text=transcript,
        max_new_tokens=400, do_sample=False, subtalker_dosample=False, repetition_penalty=1.05,
    )
    sf.write(os.path.join(here, "outputs", f"reference-serving-clone-{voice}-1.7b.wav"), wavs[0], wav_rate)
    print(voice, len(wavs[0]), "samples")
