# Qwen/Qwen3-TTS-12Hz-1.7B-Base in Bumblebee on EXLA against qwen-tts 0.1.1, cloning a 10.6 s clip, greedy, float32

| Check | Result |
|---|---|
| prompt token ids | identical |
| transcript token ids | identical |
| speaker embedding | max abs difference 1.1e-5, with values up to 15.56 |
| the clip's codes | 2112 of 2112 identical, 132 frames |

| Greedy generation | Frames | Identical frames | Time on the CPU |
|---|---|---|---|
| from the speaker embedding alone | 400 (reference 399) | first 399 | 82.1 s |
| fully | 96 (reference 96) | first 96 | 19.1 s |
| fully, from qwen-tts's embedding and codes | 96 (reference 96) | first 96 | 17.5 s |

qwen-tts took 39.6 s and 10.4 s.
