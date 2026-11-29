# Bumblebee.Audio.text_to_speech_qwen3_tts/6 cloning fully, Qwen/Qwen3-TTS-12Hz-1.7B-Base, greedy, float32 on EXLA, CPU, against qwen-tts 0.1.1's generate_voice_clone

Text: I wasn't on the flatboard before the truck roared off; I lurched, a rider grabbed me, and I sat down.

| Voice | Samples | Max abs difference to qwen-tts | Time, compiling included | Whisper large-v3-turbo transcript |
|---|---|---|---|---|
| designed-man | 184320 (reference 184320) | 3.0e-5 | 28.1 s | I wasn't on the flatboard before the truck roared off. I lurched. A rider grabbed me, and I sat down. |
| designed-woman | 151680 (reference 151680) | 3.0e-5 | 25.2 s | I wasn't on the flatboard before the truck roared off. I lurched. A rider grabbed me and I sat down. |
