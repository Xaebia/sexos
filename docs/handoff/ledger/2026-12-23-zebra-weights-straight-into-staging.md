# Zebra: weights go straight into the RTX's upload memory (2026-12-23)

- `zebra-satin`: weights that lie aligned in the file are copied from it into staging in one
  step. Before, each piece became a temporary `Vec<u32>` and was then written word by word.
- `sex-satin-v3`: `Queue::write` is one memory copy, no longer a volatile store per word. The
  fence before the GPU is told to look is unchanged.
- The load says where its time went: `[zebra.gpu] load parts_ms: sysmem= vram= compile= staging= gpu_copy=`.
- x17 (qwen3-1.7b, 922 MiB of weights): upload 0.42 s instead of 9.77 s, whole load 1.60 s
  instead of 11.02 s, about the same tokens per second. Which of the two copies cost the most
  was not measured apart.
