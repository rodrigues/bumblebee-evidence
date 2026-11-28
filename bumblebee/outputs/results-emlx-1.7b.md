# Greedy generation on EMLX, GPU, against the float32 reference

| Type | MLX_ENABLE_TF32 | Frames identical | Time | Per frame |
|---|---|---|---|---|
| f32 | 0 | first 399 of 399 | 35.0 s for 32.0 s of audio | 87.5 ms |
| bf16 | default | first 0 of 399 | 16.8 s for 32.0 s of audio | 42.0 ms |
