# Lossless weight compression in XLA

XLA can store a bf16 array in a compressed *layout*. The array keeps its shape,
its type and every bit of its values, and takes 12.625 instead of 16 bits per
element. Programs do not change. When a program uses such an array, the GPU
compiler adds the code that restores the elements where they are used.

When a language model generates text for one request, the GPU waits for weights
from memory while its arithmetic units are mostly idle. The layout spends some of
that idle compute on restoring weights, so that fewer bytes have to be read.

## Use

    import lossless_weights                     # xla/tools/lossless_weights

    step = lambda params, token: model.apply({'params': params}, token)
    params = lossless_weights.compress(
        params, lossless_weights.infer_orders(step, params, first_token))

`compress` runs once, on the GPU, when the program starts. It takes the large
bf16 arrays and compares each compressed copy with its original bit by bit before
it frees the original. An array that does not fit the format stays as it was. A
whole program is in [gemma4_example.py](gemma4_example.py).

## How it works

1. **The layout** (`xla/lossless_layout.h`). Weights of one matrix use few
   different exponents. Each block of 64 has a window of 12 exponents and 4
   others, so 4 bits name the exponent. Sign and mantissa are stored as they are.
2. **Compressing** (`CompressToBytes` in `lossless_layout_expander.cc`). Copying
   an array to the layout is an ordinary XLA program.
3. **Restoring** (`LosslessLayoutExpander`). Before the main optimizations, each
   use of a compressed parameter becomes a use of restored elements. If a loop
   only reads an array, the pass carries the bytes into the loop and restores there.
4. **Choosing where** (`decode_cost.cc`, `dot_strength_reduction.cc`). For a few
   rows of activations, elements are restored inside the product and the full
   matrix is never written to memory. For many rows the whole matrix is restored
   first and the usual matrix product follows. A cost estimate decides.
5. **Fusing** (`decode_dots.cc`, `LosslessStorageLowering`). The restore and the
   product become one kernel that reads the compressed bytes in place.
6. **Outside of programs** (`xla/pjrt`). Copies to and from the host convert.

Read the code in this order: `lossless_layout.h`, `lossless_layout_expander.h`,
its `.cc` from the bottom (`RunImpl`) to the top, `decode_cost.h`. The reasons
are in [DECISIONS.md](DECISIONS.md).

## Tests

    bazel test //xla:lossless_layout_test \
      //xla/backends/gpu/hlo/transforms:lossless_layout_expander_test \
      //xla/backends/gpu/hlo/transforms:decode_dots_test \
      //xla/backends/gpu/hlo/transforms:decode_cost_test \
      //xla/backends/gpu/hlo/transforms:dot_strength_reduction_test \
      //xla/pjrt/gpu:se_gpu_topology_description_test

With a GPU and the plugin: `lossless_weights_gpu_test.py`.

## Build and run

Tested with Python 3.12, jax and jaxlib 0.12.2.dev20261127, CUDA 13, gemma 4.0.1
and flax 0.12.12, on an RTX 4090 and an RTX 5080.

    ./configure.py --backend=CUDA --cuda_compute_capabilities=8.9
    bazel build --config=cuda //xla/pjrt/c:pjrt_c_api_gpu_plugin.so

8.9 is the compute capability of an RTX 4090. Use the one of your card (12.0 for
an RTX 5080), or autotuning fails there. XLA's
[developer guide](../developer_guide.md) describes the build container.

Then tell JAX to use the plugin. `plugin.json`:

    {"library_path": "/path/to/pjrt_c_api_gpu_plugin.so",
     "create_options": {"allocator": "bfc", "memory_fraction": 0.95,
                        "preallocate": true}}

    export PJRT_NAMES_AND_LIBRARY_PATHS=xla_lossless:/path/to/plugin.json
    export JAX_PLATFORMS=xla_lossless,cpu
    export XLA_FLAGS=--xla_gpu_cuda_data_dir=/path/to/cuda
    export LD_LIBRARY_PATH=/path/to/cuda/lib    # cuBLAS, cuDNN and the like
    export PYTHONPATH=xla/tools/lossless_weights
    python docs/lossless/gemma4_example.py CHECKPOINT TOKENIZER --lossless

CHECKPOINT and TOKENIZER are Google's Gemma 4 E4B (instruction-tuned) in Orbax
format and its tokenizer file; the [gemma library](https://github.com/google-deepmind/gemma)
says where to get them. The example uses a private function of that library to
load the weights as bf16, so another version may need a change there.

Parameters in the lossless layout switch on the fused restore by themselves. For
weights packed in another way there is a flag,
`xla_gpu_experimental_strength_reduce_decode_dots`, or `XLA_FORK_DECODE_DOTS=1`
under JAX.

## Limits

- bf16 only, sizes that are a multiple of 64, one GPU per array, NVIDIA GPUs.
- Slower, not faster, when memory traffic is not the limit, as with long prompts.
  Small models can be slower too.
- Loading a whole uncompressed model first and then compressing it can raise the
  peak memory.
- Slower for several requests at once, largely because the cost rule stops
  restoring inside the product too early. Qwen3.5-4B on an RTX 4090, two requests: 17.2 ms
  per step, uncompressed 10.1.
- CPU programs, nested tuples and the older transfer manager reject the layout.
- An uploaded array that does not fit gives an error when it is first used.
  `compress` handles this.
- A program compiled for the layout needs a runtime that knows it.
- Programs partitioned over several GPUs are rejected. Not checked: sending
  arrays between hosts, host callbacks.
- Known bugs: see [Known issues](../../README.md#known-issues).
