# Greedy generation on EMLX, GPU, against the float32 reference

| Type | MLX_ENABLE_TF32 | Frames identical | Time | Per frame |
|---|---|---|---|---|
| f32 | 0 | first 399 of 399 | 33.4 s for 32.0 s of audio | 83.5 ms |
| bf16 | default | first 0 of 399 | 19.1 s for 32.0 s of audio | 47.8 ms |
