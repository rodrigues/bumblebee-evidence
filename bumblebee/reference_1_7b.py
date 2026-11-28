# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.15.0", "transformers==4.57.3", "accelerate==1.12.0", "librosa", "soundfile", "einops", "sox", "onnxruntime", "torchaudio", "qwen-tts==0.1.1"]
# ///
# Speaks a sentence of Dom Casmurro greedily with Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign in float32 on the CPU, and records the token ids,
# the codes and the waveform in outputs/reference-1.7b.json and outputs/reference-1.7b.wav.
# Run with: uv run reference_1_7b.py path/to/snapshot
import json, os, sys, time, torch, soundfile as sf
from qwen_tts import Qwen3TTSModel

here = os.path.dirname(os.path.abspath(__file__))
tts = Qwen3TTSModel.from_pretrained(sys.argv[1], device_map="cpu", dtype=torch.float32)

text = "Uma noite destas, vindo da cidade para o Engenho Novo, encontrei no trem da Central um rapaz aqui do bairro, que eu conheço de vista e de chapéu."
instruct = "Narrador masculino brasileiro, voz grave e calma, sotaque carioca, lendo um romance em voz alta."
input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])[0]
instruct_ids = tts._tokenize_texts([tts._build_instruct_text(instruct)])[0]

start = time.time()
with torch.no_grad():
    codes, _ = tts.model.generate(
        input_ids=[input_ids], instruct_ids=[instruct_ids], languages=["portuguese"], non_streaming_mode=True,
        max_new_tokens=400, do_sample=False, subtalker_dosample=False, repetition_penalty=1.05,
    )
    seconds = time.time() - start
    wavs, rate = tts.model.speech_tokenizer.decode([{"audio_codes": codes[0]}])

sf.write(os.path.join(here, "outputs", "reference-1.7b.wav"), wavs[0], rate)
reference = {
    "text": text,
    "instruct": instruct,
    "input_ids": input_ids[0].tolist(),
    "instruct_ids": instruct_ids[0].tolist(),
    "codes": codes[0].tolist(),
    "waveform length": len(wavs[0]),
    "waveform every 2000th sample": wavs[0][::2000].tolist(),
    "seconds to generate": seconds,
}
with open(os.path.join(here, "outputs", "reference-1.7b.json"), "w") as f:
    json.dump(reference, f)
print(len(reference["codes"]), "frames in", round(seconds, 1), "s;", reference["waveform length"], "samples")
