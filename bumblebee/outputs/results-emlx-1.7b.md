# Greedy generation on EMLX, GPU, against the float32 reference

| Type | MLX_ENABLE_TF32 | Frames identical | Time | Per frame |
|---|---|---|---|---|
| f32 | 0 | first 399 of 399 | 33.6 s for 32.0 s of audio | 83.9 ms |
| bf16 | default | first 0 of 399 | 18.5 s for 32.0 s of audio | 46.1 ms |
