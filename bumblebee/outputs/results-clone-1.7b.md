# Qwen/Qwen3-TTS-12Hz-1.7B-Base in Bumblebee on EXLA against qwen-tts 0.1.1, cloning, greedy, float32

## designed-man, a 10.6 s clip

| Check | Result |
|---|---|
| prompt token ids | identical |
| transcript token ids | identical |
| speaker embedding | max abs difference 1.1e-5, with values up to 15.56 |
| the clip's codes | 2112 of 2112 identical, 132 frames |

| Greedy generation | Frames | Identical frames | Time on the CPU |
|---|---|---|---|
| from the speaker embedding alone | 400 (reference 399) | first 399 | 74.3 s |
| fully | 96 (reference 96) | first 96 | 18.3 s |
| fully, from qwen-tts's embedding and codes | 96 (reference 96) | first 96 | 16.8 s |

qwen-tts took 38.9 s and 9.5 s.

## designed-woman, a 6.6 s clip

| Check | Result |
|---|---|
| prompt token ids | identical |
| transcript token ids | identical |
| speaker embedding | max abs difference 4.0e-6, with values up to 15.26 |
| the clip's codes | 1328 of 1328 identical, 83 frames |

| Greedy generation | Frames | Identical frames | Time on the CPU |
|---|---|---|---|
| from the speaker embedding alone | 89 (reference 89) | first 89 | 15.0 s |
| fully | 79 (reference 79) | first 79 | 14.1 s |
| fully, from qwen-tts's embedding and codes | 79 (reference 79) | first 79 | 13.5 s |

qwen-tts took 9.0 s and 8.2 s.
