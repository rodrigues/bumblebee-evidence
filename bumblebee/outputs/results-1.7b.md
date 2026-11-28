# Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign in Bumblebee on EXLA against qwen-tts 0.1.1, greedy, float32

| Check | Result |
|---|---|
| prompt token ids | identical |
| instruction token ids | identical |
| frames generated | 400 (reference 399) |
| greedy frames identical | first 399 |
| talker's first code, teacher forced | 399 of 399 |
| code predictor's codes, teacher forced | 5985 of 5985 |
| waveform of the reference codes, every 2000th sample | max abs difference 1.6e-6 |
| time to generate on the CPU | 74.8 s for 32.0 s of audio (reference 38.7 s) |
