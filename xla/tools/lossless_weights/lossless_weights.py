"""Stores the large bf16 weights of a JAX program in XLA's lossless layout.

    params = lossless_weights.compress(params)

or, to store each matrix in the order in which `step(params, *args)` reads it,

    orders = lossless_weights.infer_orders(step, params, *args)
    params = lossless_weights.compress(params, orders)

Nothing else in the program changes: the arrays keep their shape, dtype and
exact values, and jit compiles for the layout they have.
"""

import functools

import jax
import jax.extend
import jax.numpy as jnp
from jax.experimental.layout import Format, Layout
from jax.sharding import SingleDeviceSharding

TILES = ((64,), (12, 4))  # see xla/lossless_layout.h
DOES_NOT_FIT = 'Array does not fit the lossless layout'


def is_lossless(x):
  layout = getattr(getattr(x, 'format', None), 'layout', None)
  return layout is not None and layout.tiling == TILES


def stored_bytes(x):
  if is_lossless(x):
    return (x.size // 64 * 101 + 3) // 4 * 4
  return x.size * x.dtype.itemsize


def supported(x, min_elements=0):
  return (
      isinstance(x, jax.Array)
      and x.dtype == jnp.bfloat16
      and x.ndim >= 2
      and x.size >= max(min_elements, 1)
      and x.size % 64 == 0
      and len(x.sharding.device_set) == 1
      and next(iter(x.sharding.device_set)).platform == 'gpu'
      and not is_lossless(x)
  )


# Autotuning would allocate the inputs once more, for a program that runs once.
@functools.partial(jax.jit, compiler_options={'xla_gpu_autotune_level': 0})
def _same_bits(a, b):
  a, b = (jax.lax.bitcast_convert_type(v, jnp.uint16) for v in (a, b))
  return jnp.all(a == b)


def _compressed(x, order):
  """A copy of `x` in the lossless layout, or None if a block does not fit."""
  order = tuple(range(x.ndim)) if order is None else tuple(order)
  try:
    y = jax.device_put(x, Format(Layout(order, TILES, 0), x.sharding))
    same = bool(_same_bits(x, y))
  except jax.errors.JaxRuntimeError as e:
    if DOES_NOT_FIT not in str(e):
      raise
    return None
  if not same:
    raise RuntimeError('the lossless layout changed a weight')
  return y


def compress_array(x, order=None):
  """Returns `x` in the lossless layout, or `x` itself if a block does not fit.

  `order` lists the dimensions from major to minor in memory. The original
  buffer is freed once the copy is verified on the device, bit by bit.
  """
  y = _compressed(x, order)
  if y is None:
    return x
  x.delete()
  return y


def compress(params, orders=None, device=None, min_elements=1 << 20):
  """Compresses the large bf16 arrays of a pytree, one at a time.

  `orders` is the result of `infer_orders`; without it arrays are stored in
  row-major order.
  With `device`, arrays are first moved there, the largest first: a model
  restored to host memory never needs its uncompressed size on the device.
  The arrays of `params` must not be used afterwards.
  """
  all_leaves, tree = jax.tree_util.tree_flatten(params)
  all_orders = [None] * len(all_leaves) if orders is None else orders
  if len(all_orders) != len(all_leaves):
    raise ValueError(f'{len(all_orders)} orders for {len(all_leaves)} arrays')
  # Tied weights are one array in several places. Each array is handled once, in
  # the first order that was inferred for it.
  index = {}  # id of an array -> its position in `leaves`
  leaves, orders = [], []
  places = []
  for x, order in zip(all_leaves, all_orders):
    i = index.setdefault(id(x), len(leaves))
    if i == len(leaves):
      leaves.append(x)
      orders.append(None)
    orders[i] = orders[i] or order
    places.append(i)
  x = all_leaves = None  # a reference would keep a freed array

  def result_tree(leaves):
    return jax.tree_util.tree_unflatten(tree, [leaves[i] for i in places])

  if device is not None:
    result = [None] * len(leaves)
    sizes = [getattr(x, 'size', 0) for x in leaves]
    for i in sorted(range(len(leaves)), key=sizes.__getitem__, reverse=True):
      x = leaves[i]
      leaves[i] = None  # frees the host copy
      if isinstance(x, jax.Array):
        x = jax.device_put(x, SingleDeviceSharding(device))
      if supported(x, min_elements):
        x = compress_array(x, orders[i])
      result[i] = x
    return result_tree(result)

  # The allocator can keep a small remainder of a free chunk unused, so a copy
  # in the place of one original may save nothing. Go through the arrays by
  # address and free neighbors together: they merge. The small arrays in between
  # would keep them apart, so they wait on the host.
  is_large = [supported(x, min_elements) for x in leaves]
  small = {}
  for i, x in enumerate(leaves):
    if not is_large[i] and isinstance(x, jax.Array) and x.size < min_elements:
      small[i] = (jax.device_get(x), x.sharding)
      x.delete()
  indices = [i for i in range(len(leaves)) if is_large[i]]
  indices.sort(key=lambda i: leaves[i].unsafe_buffer_pointer())
  limit = max((leaves[i].nbytes for i in indices), default=0)
  originals = []
  for i in indices:
    y = _compressed(leaves[i], orders[i])
    if y is None:
      continue
    originals.append(leaves[i])
    leaves[i] = y
    if sum(x.nbytes for x in originals) >= limit:
      for x in originals:
        x.delete()
      originals = []
  for x in originals:
    x.delete()
  for i, (x, sharding) in small.items():
    leaves[i] = jax.device_put(x, sharding)
  return result_tree(leaves)


def infer_orders(fn, params, *args):
  """Storage order for each leaf of `params`, from how `fn` multiplies it.

  A product is fastest when the dimensions it sums over are the minor ones in
  memory. Traces `fn(params, *args)` without running it and follows each leaf
  to its first dot_general. Returns a list in leaf order, None if not found.
  """
  jaxpr = jax.make_jaxpr(fn)(params, *args).jaxpr
  leaves = jax.tree_util.tree_leaves(params)
  orders = [None] * len(leaves)

  def visit(jaxpr, tracked):
    # tracked: variable -> (leaf, for each dimension the leaf's dimension)
    env = {v: t for v, t in zip(jaxpr.invars, tracked) if t is not None}

    def get(v):
      return None if isinstance(v, jax.extend.core.Literal) else env.get(v)

    for eqn in jaxpr.eqns:
      name, p = eqn.primitive.name, eqn.params
      ins = [get(v) for v in eqn.invars]
      if not any(t is not None for t in ins):
        continue
      if name == 'dot_general':
        for t, summed in zip(ins, p['dimension_numbers'][0]):
          if t is not None and orders[t[0]] is None:
            leaf, dims = t
            minor = [dims[d] for d in summed]
            major = set(range(leaves[leaf].ndim)) - set(minor)
            orders[leaf] = tuple(sorted(major)) + tuple(minor)
      elif name == 'transpose' and ins[0] is not None:
        leaf, dims = ins[0]
        env[eqn.outvars[0]] = (leaf, [dims[d] for d in p['permutation']])
      elif name in ('convert_element_type', 'copy', 'optimization_barrier'):
        env.update({o: t for o, t in zip(eqn.outvars, ins) if t is not None})
      elif name == 'while':
        nc, nb = p['cond_nconsts'], p['body_nconsts']
        visit(p['body_jaxpr'].jaxpr, ins[nc : nc + nb] + ins[nc + nb :])
      elif name == 'scan':
        inner = p['jaxpr'].jaxpr
        visit(inner, [
            # The body sees one slice of an operand that is scanned over.
            t and (t[0], t[1][outer.aval.ndim - v.aval.ndim :])
            for t, outer, v in zip(ins, eqn.invars, inner.invars)
        ])
      elif name == 'cond':
        for branch in p['branches']:
          visit(branch.jaxpr, ins[1:])
      else:  # jit, checkpoint, custom derivatives: one operand per variable
        for key in ('jaxpr', 'call_jaxpr', 'fun_jaxpr'):
          inner = getattr(p.get(key), 'jaxpr', p.get(key))
          if inner is not None and len(inner.invars) == len(ins):
            visit(inner, ins)
            break

  start = [(i, tuple(range(x.ndim))) for i, x in enumerate(leaves)]
  visit(jaxpr, start + [None] * (len(jaxpr.invars) - len(leaves)))
  return orders
