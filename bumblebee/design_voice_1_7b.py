# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==4.57.3", "accelerate==1.12.0", "librosa", "soundfile", "einops", "sox", "onnxruntime", "torchaudio", "qwen-tts==0.1.1"]
# ///
# Designs inputs/designed-woman.wav, a clip of a woman's voice for cloning, with Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign in float32 on the CPU, sampling from seed 0.
# inputs/designed-man.wav came from the same model, in bfloat16 on the GPU, as the voice of Mississippi Gene in a scene from On the Road.
# Run with: uv run design_voice_1_7b.py path/to/voice-design-snapshot
import os, sys, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

here = os.path.dirname(os.path.abspath(__file__))
tts = Qwen3TTSModel.from_pretrained(sys.argv[1], device_map="cpu", dtype=torch.float32)

transcript = "Honey, I've run this diner thirty-one years. You want the special, you get the special. You want a menu, you can read the wall."
description = "A gravelly, sharp-tongued diner waitress in her late sixties from Brooklyn, a smoker's rasp, thick New York accent, fast and dry, amused and a little impatient"

torch.manual_seed(0)
with torch.no_grad():
    wavs, rate = tts.generate_voice_design(text=transcript, instruct=description, language="English")
sf.write(os.path.join(here, "inputs", "designed-woman.wav"), wavs[0], rate)
print(round(len(wavs[0]) / rate, 1), "s at", rate, "Hz")
