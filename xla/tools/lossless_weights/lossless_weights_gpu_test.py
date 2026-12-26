"""End-to-end checks on a GPU, through JAX.

Stored weights must match bit by bit; matrix products may differ by rounding.
"""

import jax
from jax.experimental.layout import Format, Layout
import jax.numpy as jnp
import lossless_weights as lw
import numpy as np

GPU = jax.devices()[0]
RNG = np.random.default_rng(0)


def weights(*shape):
  x = RNG.standard_normal(shape, np.float32) * 0.02
  return np.array(jnp.asarray(x, jnp.bfloat16))


def lossless_format(order):
  sharding = jax.sharding.SingleDeviceSharding(GPU)
  return Format(Layout(order, lw.TILES, 0), sharding)


def bits(x):
  return np.asarray(x).view(np.uint16)


def same(a, b):
  return np.array_equal(bits(a), bits(b))


def fails(f, message):
  try:
    jax.block_until_ready(f())
  except (jax.errors.JaxRuntimeError, ValueError) as e:
    assert message in str(e), e
    return True
  return False


def test_every_bit_pattern():
  x = np.arange(65536, dtype=np.uint16).view(jnp.bfloat16).reshape(256, 256)
  y = lw.compress_array(jax.device_put(x, GPU), (0, 1))
  assert lw.is_lossless(y) and same(x, y)


def test_every_order():
  x = weights(4, 32, 6)
  for order in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
    y = lw.compress_array(jax.device_put(x, GPU), order)
    assert lw.is_lossless(y) and same(x, y), order
    assert same(x, jax.jit(lambda y: y)(y))
    assert same(x[1:3, :, 5], jax.jit(lambda y: y[1:3, :, 5])(y))


def test_upload_from_host_compresses():
  x = weights(64, 128)
  for order in [(0, 1), (1, 0)]:
    y = jax.device_put(x, lossless_format(order))
    assert lw.is_lossless(y) and same(x, y)
    assert same(x * 2, jax.jit(lambda y: y * 2)(y))


def test_copies():
  x = weights(64, 128)
  y = lw.compress_array(jax.device_put(x, GPU), (1, 0))
  assert same(x, jax.device_put(y, jax.devices('cpu')[0]))
  assert same(x, jnp.copy(y))
  pinned = jax.sharding.SingleDeviceSharding(GPU, memory_kind='pinned_host')
  assert same(x, jax.device_put(y, pinned))


def test_other_order_is_rejected_or_recompiled():
  x = weights(64, 64)
  a = lw.compress_array(jax.device_put(x, GPU), (0, 1))
  b = lw.compress_array(jax.device_put(x, GPU), (1, 0))
  f = jax.jit(lambda w: w * 3)
  assert same(f(a), f(b))
  compiled = f.lower(a).compile()
  assert same(compiled(a), x * 3)
  assert fails(lambda: compiled(b), 'layout') or same(compiled(b), x * 3)


def test_array_that_does_not_fit():
  x = weights(64, 128)
  # 20 exponents in one block, ten apart.
  x[3, :20] = (np.arange(20, dtype=np.uint16) * 10 << 7).view(jnp.bfloat16)
  assert fails(lambda: jax.device_put(x, lossless_format((0, 1))), 'fit')
  on_gpu = jax.device_put(x, GPU)
  assert fails(lambda: jax.device_put(on_gpu, lossless_format((0, 1))), 'fit')
  kept = lw.compress({'w': on_gpu}, min_elements=1)['w']
  assert not lw.is_lossless(kept) and same(x, kept)


def test_control_flow():
  x = weights(4, 128, 128)
  v = jnp.asarray(weights(128))
  y = lw.compress_array(jax.device_put(x, GPU), (0, 1, 2))
  raw = jax.device_put(x, GPU)

  def scan(w, v):
    return jax.lax.scan(lambda v, w: (jnp.tanh(w @ v), v), v, w)

  def loop(w, v):
    body = lambda s: (s[0] + 1, jnp.tanh(w[s[0] % 4] @ s[1]))
    return jax.lax.while_loop(lambda s: s[0] < 7, body, (0, v))[1]

  def cond(w, v):
    return jax.lax.cond(v[0] > 0, lambda: w[0] @ v, lambda: w[1].T @ v)

  def returned(w, v):
    body = lambda s: (s[0] + 1, s[1], jnp.tanh(s[1][0] @ s[2]))
    return jax.lax.while_loop(lambda s: s[0] < 3, body, (0, w, v))[1]

  def grad(w, v):
    return jax.grad(lambda w: jnp.sum(jnp.float32(w[2] @ v)))(w)

  assert same(jax.jit(returned)(y, v), x)
  for f in (scan, loop, cond, grad, jax.vmap(lambda w, v: w @ v, (0, None))):
    a, b = jax.jit(f)(raw, v), jax.jit(f)(y, v)
    for p, q in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
      p, q = np.float32(p), np.float32(q)
      # The products are summed in another order.
      assert np.abs(p - q).max() <= 0.02 * np.abs(p).max(), f


def test_donation():
  x = weights(64, 128)
  y = lw.compress_array(jax.device_put(x, GPU), (0, 1))
  assert same(jax.jit(lambda w: w + w, donate_argnums=0)(y), x + x)


if __name__ == '__main__':
  for name, test in list(globals().items()):
    if name.startswith('test_'):
      test()
      print('ok', name, flush=True)
