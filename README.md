# PlantAI

## GPU setup (Linux + NVIDIA)

TensorFlow's Linux wheel expects system CUDA libraries, but this project gets
them from PyPI via the `tensorflow[and-cuda]` extra, managed by `uv`.

`src/sitecustomize.py` preloads the CUDA libraries that TensorFlow's wheel does
not include in its library search path (`cusolver`, `curand`, `cuda_nvrtc`). It
runs automatically for any Python process in the uv environment, so no system
CUDA toolkit or `LD_LIBRARY_PATH` tweaks are needed.

Verify GPU access with:

```sh
uv run python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

The output should list `/physical_device:GPU:0`. Note that TensorFlow reserves
most of the GPU's memory by default; to let it grow on demand, add this early
in your code:

```python
for gpu in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(gpu, True)
```
