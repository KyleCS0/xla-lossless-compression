# Lossless weight compression in XLA

**Up to 29% faster LLM text generation and 21% smaller weights, with every bit of the bf16 weights intact.**

Text generation waits on memory while the GPU's compute sits mostly idle. This version of [XLA](https://github.com/openxla/xla) puts that compute to work: weights stay compressed in GPU memory and are restored *inside* the matrix-multiply kernel. The compiler generates these kernels, so model code does not change.

| Model | Tokens per second | Speedup | Weights (GB) |
|---|---:|---:|---:|
| Gemma 4 12B | 36.3 → **46.9** | **+29%** | 23.8 → 18.8 |
| Qwen3.5-9B | 54.7 → **69.0** | **+26%** | 17.9 → 14.1 |
| Qwen3.5-4B | 100.3 → **122.8** | **+22%** | 8.4 → 6.6 |
| Gemma 4 E4B | 85.7 → **104.3** | **+22%** | 15.0 → 11.9 |

*RTX 4090, one request at a time, against unmodified JAX. [How this was measured](#measurement) · [Where it is slower](#limits)*

## How it works

1. **Format.** Each block of 64 weights keeps signs and mantissas and shortens exponents to 4-bit codes. A weight takes 12.625 bits instead of 16. This is a new XLA *layout*, meaning how an array is stored in memory: [lossless_layout.h](xla/lossless_layout.h).
2. **Compress.** At startup, the GPU compresses each large matrix and compares every bit with the original. Matrices that do not fit stay uncompressed: [lossless_weights.py](xla/tools/lossless_weights/lossless_weights.py).
3. **Restore.** A compiler pass adds the restoring code where weights are used: [lossless_layout_expander.cc](xla/backends/gpu/hlo/transforms/lossless_layout_expander.cc).
4. **Fuse.** A cost rule chooses whether to restore inside the matrix product or before it: [decode_cost.cc](xla/backends/gpu/hlo/transforms/decode_cost.cc). Inside, one kernel reads the compressed bytes directly: [decode_dots.cc](xla/backends/gpu/hlo/transforms/decode_dots.cc).

The changes are the commits on top of the [import commit](../../commits/main), XLA `2bc5b18` of 14 December 2026. The reasons for each choice are in [DECISIONS.md](docs/lossless/DECISIONS.md).

## Use

```python
import lossless_weights

step = lambda params, token: model.apply({'params': params}, token)
params = lossless_weights.compress(
    params, lossless_weights.infer_orders(step, params, token))
```

See the [full example](docs/lossless/gemma4_example.py) and [build notes](docs/lossless/README.md).

## Limits

- **Prompts:** processing them is slower. Each weight is used for many tokens at once, so reading it is a small part of the work, and restoring it only adds to that. Gemma 4 E4B, RTX 4090: 87 to 102 ms for 256 tokens, 413 to 425 ms for 4,096.
- **Several requests at once:** slower, largely because the cost rule is too pessimistic about restoring inside the product. Qwen3.5-4B, RTX 4090, two requests: 10.1 ms per step uncompressed, 17.2 ms compressed.
- **Small models** can be slower.
- **Speed alone does not need a new layout.** For one request, a JAX tool that rewrites the program on stock XLA comes within about 3% on Gemma 4 E4B and both Qwen models, but ran out of memory on Gemma 4 12B. With the layout, weights stay ordinary JAX arrays, and the compiler decides where to restore them.
- **Scope:** bf16 only, one NVIDIA GPU.
- **Exactness** is about the bf16 weights. Google's E4B checkpoint is float32 and is converted to bf16 first, in both runs. Generated text can differ, because the new kernels round differently.

## Measurement

- **Setup:** RTX 4090, 256-token prompt, 128 new tokens. Qwen and Gemma 4 12B run as text-only models with made-up prompts.
- **The gain comes from compression,** not from a different XLA: this version without compression is as fast as unmodified JAX (Gemma 4 E4B: 11.61 against 11.67 ms per token, 9.59 with compression).
- **Memory reads,** from GPU counters: 9.34 to 7.41 GB per token (−21%) for Gemma 4 E4B.
- **Gemma 4 12B:** uncompressed, it leaves no room on a 24 GB card for XLA to tune its kernels, so those were tuned in a separate run without weights.
- **Example:** [gemma4_example.py](docs/lossless/gemma4_example.py) runs Gemma 4 E4B both ways and prints the weight size and the time of one answer. The benchmark scripts behind the table are not included yet.

## Known issues

- Models that stack all layers in one array and loop over them run much slower: 26 to 47 times in a small test model.
- A program that returns a compressed array and also reads its own result tuple can get wrong values.
- Two rare transfers are unsafe: uploading into a donated buffer, and copying to a host literal that has the lossless layout.
- `DecodeReductionFusion` can fail to compile a program that also returns the restored values.
- The device attribute `dma_buf_supported` is hidden, because the JAX version used here cannot read it. Two upstream tests expect it.

## Related work

Other projects build lossless weights into a hand-written kernel or an engine of their own. Here they are a memory layout in a general compiler: XLA generates the kernels, for the model code you already have.

- [ZipServ](https://arxiv.org/abs/2603.17435) uses a hand-written matrix-multiply kernel, evaluated on batches of 8 and more. This project targets one request at a time.
- [Glyd](https://github.com/surya-koritala/Glyd) compresses further, but runs the model families its own engine supports. This project works on JAX programs.

License: [Apache 2.0](LICENSE). XLA's own README is [XLA_README.md](XLA_README.md).
