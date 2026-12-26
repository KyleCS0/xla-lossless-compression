"""Gemma 4 E4B with Google's gemma library, with and without lossless weights.

    python gemma4_example.py CHECKPOINT TOKENIZER [--lossless]

Run it with the PJRT plugin of this repository (see README.md). Only the two
marked statements differ from an ordinary JAX program.
"""

import argparse
import time

from gemma import gm
from gemma.gm.ckpts import _checkpoint
import jax
import jax.numpy as jnp
import lossless_weights
import orbax.checkpoint as ocp

parser = argparse.ArgumentParser()
parser.add_argument('checkpoint')
parser.add_argument('tokenizer')
parser.add_argument('--lossless', action='store_true')
args = parser.parse_args()

# The checkpoint is stored in float32. It is loaded as bf16 in both modes.
metadata, _ = _checkpoint._get_metadata_and_path(
    ocp.StandardCheckpointer(), args.checkpoint
)
target = _checkpoint._CheckpointTree.shape_dtype_struct_like(tree=metadata)
target = target.as_nested(remove_mm=True).tree
device = jax.sharding.SingleDeviceSharding(jax.devices()[0])
target = jax.tree.map(
    lambda x: jax.ShapeDtypeStruct(x.shape, jnp.bfloat16, sharding=device),
    target,
)
params = gm.ckpts.load_params(
    args.checkpoint, params=target, donate=False, text_only=True
)
params.pop('audio_encoder', None)  # not part of the text model
model = gm.nn.Gemma4_E4B(text_only=True)

if args.lossless:
  # Added, 1 of 2: how the program reads its weights, one token at a time.
  step = lambda params, token: model.apply({'params': params}, token)
  # Added, 2 of 2: store them that way, in the lossless layout.
  params = lossless_weights.compress(
      params,
      lossless_weights.infer_orders(step, params, jnp.ones((1, 1), jnp.int32)),
  )

leaves = jax.tree.leaves(params)
stored = sum(lossless_weights.stored_bytes(x) for x in leaves)
print(f'weights in GPU memory: {stored / 1e9:.2f} GB')

sampler = gm.text.Sampler(
    model=model,
    params=params,
    tokenizer=gm.text.Gemma4Tokenizer(path=args.tokenizer),
    cache_length=1024,
)
prompt = 'Explain in a few sentences why the sky is blue.'
sampler.sample(prompt, max_new_tokens=200)  # compiles
start = time.perf_counter()
text = sampler.sample(prompt, max_new_tokens=200)
print(f'{time.perf_counter() - start:.2f} s for the whole answer')
print(text)
