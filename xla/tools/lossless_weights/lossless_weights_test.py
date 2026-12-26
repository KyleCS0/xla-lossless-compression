"""Tests that need no GPU. Run with an unmodified CPU jax."""

import jax
import jax.numpy as jnp
import lossless_weights as lw


def test_infer_orders():
  p = {
      'a': jnp.zeros((2, 8, 4)),
      'b': jnp.zeros((4, 8)),
      'c': jnp.zeros((3, 4, 8)),
      'e': jnp.zeros((16, 8)),
      'n': jnp.zeros(8),
  }

  def f(p, ids):
    x = p['e'][ids] * p['n']

    @jax.jit
    def layer(x, a, b):
      return jnp.einsum('NDF,TD->TNF', a, x)[:, 0] @ b.astype(jnp.float32)

    def body(state):
      return state[0] + 1, layer(state[1], p['a'], p['b'])

    _, x = jax.lax.while_loop(lambda state: state[0] < 3, body, (0, x))
    return x @ p['e'].T, jnp.einsum('TD,NHD->TNH', x, p['c'])

  orders = lw.infer_orders(f, p, jnp.array([1, 2]))
  assert orders == [(0, 2, 1), (1, 0), (0, 1, 2), (0, 1), None]


def test_infer_orders_of_scanned_layers():
  p = {'fixed': jnp.zeros((8, 8)), 'layers': jnp.zeros((3, 8, 8))}

  def f(p, x):
    body = lambda x, w: (w @ (x @ p['fixed']), None)
    return jax.lax.scan(body, x, p['layers'])[0]

  assert lw.infer_orders(f, p, jnp.zeros(8)) == [(1, 0), (0, 1, 2)]


def test_compress_leaves_other_arrays_alone():
  p = {
      'float32': jnp.zeros((64, 64)),
      'vector': jnp.zeros(4096, jnp.bfloat16),
      'odd': jnp.zeros((3, 65), jnp.bfloat16),
      'int': 3,
  }
  q = lw.compress(p, min_elements=1)
  assert all(q[k] is p[k] for k in p)
  q = lw.compress(p, min_elements=5000)  # the last two are small now
  assert q['float32'].shape == (64, 64) and q['int'] == 3
  assert q['vector'].dtype == jnp.bfloat16 and not q['vector'].any()


def test_compress_keeps_tied_arrays_tied():
  w = jnp.arange(16.0)
  q = lw.compress({'a': w, 'b': w, 'c': jnp.ones(4)})
  assert q['a'] is q['b'] and q['a'][3] == 3 and q['c'][0] == 1


if __name__ == '__main__':
  test_infer_orders()
  test_infer_orders_of_scanned_layers()
  test_compress_leaves_other_arrays_alone()
  test_compress_keeps_tied_arrays_tied()
  print('ok')
