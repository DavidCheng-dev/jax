# Copyright 2024 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import functools
from typing import Literal

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax._src import test_util as jtu
from jax._src import hypothesis_test_util as htu
from jax.experimental.pallas import tpu as pltpu
import jax.experimental.pallas.ops.tpu.megablox as mblx
import jax.numpy as jnp
import numpy as np

import hypothesis as hp
import hypothesis.strategies as hps

jax.config.parse_flags_with_absl()

P = jax.sharding.PartitionSpec

partial = functools.partial

htu.setup_hypothesis(max_examples=10)

@hps.composite
def group_strategy(
    draw: hps.DrawFn,
    max_groups: int = 32,
    max_stride: int = 32,
    min_groups: int = 1,
) -> tuple[int, int]:
  assert max_stride <= max_groups

  # Sample the number of groups owned by each shard.
  group_stride = draw(hps.integers(min_value=1, max_value=max_stride))

  # Sample the number of groups as a multiple of the stride to ensure that we
  # have an equal number of groups per shard. Round down s.t. num_groups <=
  # max_groups.
  num_groups = group_stride * draw(
      hps.integers(min_value=min_groups, max_value=max_groups // group_stride)
  )
  return num_groups, group_stride

@hps.composite
def group_sizes_strategy(
    draw: hps.DrawFn, m: int, num_groups: int
) -> jnp.ndarray:
  # Randomly sample the ends of the groups in the m-dimension. Let the fuzzer
  # sample with replacement so that it's possible to get zero-sized groups, and
  # allow the final group to end at or before 'm' so sum(group_sizes) <= m.
  ends = np.sort(
      np.array(
          [
              draw(hps.integers(min_value=0, max_value=m))
              for _ in range(num_groups)
          ],
          dtype=np.int32,
      ),
  )

  # Calculate the run starts by shifting ends 1 to the right. The first run
  # starts at zero.
  starts = np.concatenate([np.zeros(1, dtype=np.int32), ends[:-1]])
  return jnp.array(ends - starts, dtype=jnp.int32)

GROUPED_MATMUL_TESTS = (
    (128, 128, 128),  # Small
    (512, 2048, 256),  # Big
    (128, 8, 16),  # Test partial tiles.
)

def random_dense(
    rng: np.random.RandomState,
    shape: tuple[int, ...],
    dtype: jax.typing.DTypeLike,
    limit: int | None = None,
) -> jnp.ndarray:
  if limit is None:
    limit = 1 / np.prod(shape)
  x = jtu.rand_uniform(rng, low=-limit, high=limit)(shape, dtype)
  return jnp.asarray(x).astype(jnp.bfloat16).astype(dtype)

def dot(
    lhs: jnp.ndarray,
    rhs: jnp.ndarray,
    transpose_lhs: bool = False,
    transpose_rhs: bool = False,
    preferred_element_type: jax.typing.DTypeLike = jnp.float32,
) -> jnp.ndarray:
  lhs = jnp.transpose(lhs) if transpose_lhs else lhs
  rhs = jnp.transpose(rhs) if transpose_rhs else rhs
  return jax.lax.dot(lhs, rhs, preferred_element_type=preferred_element_type)

@partial(
    jax.jit,
    static_argnames=("group_sizes", "preferred_element_type"),
)
def reference_gmm(
    lhs: jnp.ndarray,
    rhs: jnp.ndarray,
    group_sizes: tuple[int, ...],
    preferred_element_type: jax.typing.DTypeLike = jnp.float32,
) -> jnp.ndarray:

  start = 0
  out = []
  for i, size in enumerate(group_sizes):
    result = dot(
        lhs[start : start + size, :],
        rhs[i, :, :],
        preferred_element_type=preferred_element_type,
    )

    out.append(result)
    start += group_sizes[i]
  if start < lhs.shape[0]:
    out.append(
        jnp.zeros(
            (lhs.shape[0] - start, rhs.shape[2]),
            dtype=preferred_element_type,
        )
    )
  return jnp.concatenate(out, axis=0)

def tolerances(
    lhs_dtype: jax.typing.DTypeLike,
    rhs_dtype: jax.typing.DTypeLike,
    out_dtype: jax.typing.DTypeLike,
) -> tuple[float, float]:
  if (
      lhs_dtype == jnp.bfloat16
      or rhs_dtype == jnp.bfloat16
      or out_dtype == jnp.bfloat16
  ):
    if jtu.is_device_tpu(7):
      return 2e-2, 1e-2
    return 1e-3, 1e-2  # atol, rtol
  return 1e-3, 1e-5  # atol, rtol

TAIL_ZEROING_TEST_CASES = (
    dict(
        testcase_name="all_zero",
        m=256,
        k=128,
        n=128,
        tiling=(128, 128, 128),
        group_sizes=(0, 0),
        transpose_rhs=False,
        dtype=jnp.float32,
    ),
    dict(
        testcase_name="partial_last_tile",
        m=256,
        k=128,
        n=128,
        tiling=(128, 128, 128),
        group_sizes=(60, 80),
        transpose_rhs=False,
        dtype=jnp.float32,
    ),
    dict(
        testcase_name="unaligned_boundary",
        m=256,
        k=256,
        n=256,
        tiling=(64, 128, 128),
        group_sizes=(10, 60, 0, 15),
        transpose_rhs=False,
        dtype=jnp.float32,
    ),
    dict(
        testcase_name="single_tile_partial",
        m=128,
        k=128,
        n=128,
        tiling=(128, 128, 128),
        group_sizes=(60, 40),
        transpose_rhs=False,
        dtype=jnp.float32,
    ),
    dict(
        testcase_name="transpose_rhs_bf16",
        m=256,
        k=128,
        n=128,
        tiling=(128, 128, 128),
        group_sizes=(60, 80),
        transpose_rhs=True,
        dtype=jnp.bfloat16,
    ),
)


class _GroupedMatmulTailCheckMixin:

  def assert_allclose(
      self,
      out: jnp.ndarray,
      expected_out: jnp.ndarray,
      *,
      atol: float = 1e-5,
      rtol: float = 1e-5,
  ):
    self.assertEqual(out.dtype, expected_out.dtype)
    np.testing.assert_allclose(
        out.astype(jnp.float32),
        expected_out.astype(jnp.float32),
        atol=atol,
        rtol=rtol,
    )

  def _assert_tail_zeroing_and_grad(
      self,
      *,
      m: int,
      k: int,
      n: int,
      tiling: tuple[int, int, int],
      group_sizes: tuple[int, ...],
      transpose_rhs: bool,
      dtype: jax.typing.DTypeLike,
      interpret: bool | pltpu.InterpretParams,
  ):
    active_rows = sum(group_sizes)
    lhs = random_dense(self.rng(), (m, k), dtype, limit=1)
    rhs_base = random_dense(
        self.rng(), (len(group_sizes), k, n), dtype, limit=1
    )
    rhs_arg = rhs_base.swapaxes(1, 2) if transpose_rhs else rhs_base
    gs = jnp.array(group_sizes, dtype=jnp.int32)
    atol, rtol = tolerances(dtype, dtype, dtype)

    gmm_fn = lambda l, r: mblx.gmm(
        l,
        r,
        gs,
        preferred_element_type=dtype,
        tiling=tiling,
        transpose_rhs=transpose_rhs,
        interpret=interpret,
    )
    ref_fn = lambda l, r: jax.lax.ragged_dot(
        l,
        r.swapaxes(1, 2) if transpose_rhs else r,
        gs,
        preferred_element_type=dtype,
    )

    out, vjpfun = jax.vjp(gmm_fn, lhs, rhs_arg)
    ref_out, ref_vjpfun = jax.vjp(ref_fn, lhs, rhs_arg)
    np.testing.assert_array_equal(
        np.asarray(out[active_rows:], dtype=np.float32), 0.0
    )
    self.assert_allclose(out, ref_out, atol=atol, rtol=rtol)

    # Even when forward output tail rows are masked in the loss, custom VJP
    # grad_lhs tail rows must be zero.
    valid = (jnp.arange(m) < active_rows)[:, None]
    grad_lhs_masked = jax.grad(
        lambda l: jnp.sum(
            jnp.where(valid, gmm_fn(l, rhs_arg), 0.0).astype(jnp.float32) ** 2
        )
    )(lhs)
    ref_grad_lhs_masked = jax.grad(
        lambda l: jnp.sum(
            jnp.where(valid, ref_fn(l, rhs_arg), 0.0).astype(jnp.float32) ** 2
        )
    )(lhs)
    np.testing.assert_array_equal(
        np.asarray(grad_lhs_masked[active_rows:], dtype=np.float32), 0.0
    )
    self.assert_allclose(
        grad_lhs_masked, ref_grad_lhs_masked, atol=atol, rtol=rtol
    )

    # Full VJP with non-zero cotangents and NaN-poisoned tail cotangents.
    cotangent = random_dense(self.rng(), (m, n), dtype, limit=1)
    nan_tail_cotangent = jnp.where(valid, cotangent, jnp.nan)
    for ct in (cotangent, nan_tail_cotangent):
      grad_lhs, grad_rhs = vjpfun(ct)
      ref_grad_lhs, ref_grad_rhs = ref_vjpfun(ct)
      np.testing.assert_array_equal(
          np.asarray(grad_lhs[active_rows:], dtype=np.float32), 0.0
      )
      self.assert_allclose(grad_lhs, ref_grad_lhs, atol=atol, rtol=rtol)
      self.assert_allclose(grad_rhs, ref_grad_rhs, atol=atol, rtol=rtol)

  def _assert_sharded_tail_zeroing(
      self, *, interpret: bool | pltpu.InterpretParams
  ):
    m, k, n = 256, 256, 256
    tiling = (64, 128, 128)
    group_sizes = jnp.array([60, 80, 30, 0], dtype=jnp.int32)
    active_rows = 170
    lhs = random_dense(self.rng(), (m, k), jnp.float32, limit=1)
    rhs = random_dense(self.rng(), (4, k, n), jnp.float32, limit=1)
    cotangent = random_dense(self.rng(), (m, n), jnp.float32, limit=1)

    def sharded_gmm(l, r):
      out0 = mblx.gmm(
          l,
          r[:2],
          group_sizes,
          jnp.float32,
          tiling=tiling,
          interpret=interpret,
      )
      return mblx.gmm(
          l,
          r[2:],
          group_sizes,
          jnp.float32,
          tiling=tiling,
          group_offset=jnp.array(2, dtype=jnp.int32),
          existing_out=out0,
          interpret=interpret,
      )

    out, vjpfun = jax.vjp(sharded_gmm, lhs, rhs)
    ref_out, ref_vjpfun = jax.vjp(
        lambda l, r: jax.lax.ragged_dot(l, r, group_sizes), lhs, rhs
    )
    np.testing.assert_array_equal(
        np.asarray(out[active_rows:], dtype=np.float32), 0.0
    )
    self.assert_allclose(out, ref_out, atol=1e-4, rtol=1e-4)

    grad_lhs, grad_rhs = vjpfun(cotangent)
    ref_grad_lhs, ref_grad_rhs = ref_vjpfun(cotangent)
    np.testing.assert_array_equal(
        np.asarray(grad_lhs[active_rows:], dtype=np.float32), 0.0
    )
    self.assert_allclose(grad_lhs, ref_grad_lhs, atol=1e-4, rtol=1e-4)
    self.assert_allclose(grad_rhs, ref_grad_rhs, atol=1e-4, rtol=1e-4)

    # Verify existing_out rows outside the active shard are preserved untouched.
    sentinel = jnp.full((m, n), 7.5, dtype=jnp.float32)
    out_preserved = mblx.gmm(
        lhs,
        rhs[1:2],
        group_sizes,
        jnp.float32,
        tiling=tiling,
        group_offset=jnp.array(1, dtype=jnp.int32),
        existing_out=sentinel,
        interpret=interpret,
    )
    np.testing.assert_array_equal(
        np.asarray(out_preserved[:60], dtype=np.float32), 7.5
    )
    np.testing.assert_array_equal(
        np.asarray(out_preserved[140:], dtype=np.float32), 7.5
    )
    self.assert_allclose(
        out_preserved[60:140], ref_out[60:140], atol=1e-4, rtol=1e-4
    )


# TODO(tgale): Fix errors with strict dtype promotion.
@jtu.with_config(jax_numpy_dtype_promotion="standard")
@jtu.thread_unsafe_test_class(condition=not htu.hypothesis_is_thread_safe())
class GroupedMatmulTest(_GroupedMatmulTailCheckMixin, jtu.JaxTestCase):

  def setUp(self):
    if not jtu.test_device_matches(["tpu"]):
      self.skipTest("Test requires TPU device.")

    super().setUp()

  def gmm_test(
      self,
      m: int,
      k: int,
      n: int,
      data: hps.SearchStrategy[hps.DataObject],
      interpret: bool = False,
  ):
    num_groups, _ = data.draw(group_strategy(max_stride=1))
    lhs_dtype, rhs_dtype, out_dtype = (
        data.draw(hps.sampled_from([jnp.float32, jnp.bfloat16]))
        for _ in range(3)
    )
    transpose_rhs = data.draw(hps.booleans())

    lhs = random_dense(self.rng(), (m, k), lhs_dtype, limit=1)
    rhs = random_dense(self.rng(), (num_groups, k, n), rhs_dtype, limit=1)
    group_sizes = data.draw(group_sizes_strategy(m=m, num_groups=num_groups))

    out, vjpfun = jax.vjp(
        jax.jit(
            partial(
                mblx.gmm,
                preferred_element_type=out_dtype,
                transpose_rhs=transpose_rhs,
                interpret=interpret,
            )
        ),
        lhs,
        rhs.swapaxes(1, 2) if transpose_rhs else rhs,
        group_sizes,
    )

    def reference_fn(lhs, rhs, group_sizes, preferred_element_type):
      rhs = rhs.swapaxes(1, 2) if transpose_rhs else rhs
      return reference_gmm(
          lhs, rhs, group_sizes, preferred_element_type=preferred_element_type
      )

    expected_out, reference_vjpfun = jax.vjp(
        partial(reference_fn, preferred_element_type=out_dtype),
        lhs,
        rhs.swapaxes(1, 2) if transpose_rhs else rhs,
        tuple(int(x) for x in group_sizes),
    )
    self.assertEqual(out.dtype, out_dtype)
    self.assertEqual(expected_out.dtype, out_dtype)

    atol, rtol = tolerances(lhs_dtype, rhs_dtype, out_dtype)
    self.assert_allclose(out, expected_out, atol=atol, rtol=rtol)

    cotangent = random_dense(self.rng(), (m, n), out_dtype, limit=1)
    grad_lhs, grad_rhs, *_ = vjpfun(cotangent)
    expected_grad_lhs, expected_grad_rhs, *_ = reference_vjpfun(cotangent)
    self.assert_allclose(grad_lhs, expected_grad_lhs, atol=atol, rtol=rtol)
    self.assert_allclose(grad_rhs, expected_grad_rhs, atol=atol, rtol=rtol)

  @parameterized.parameters(*GROUPED_MATMUL_TESTS)
  @hp.given(hps.data())
  def test_gmm(
      self,
      m: int,
      k: int,
      n: int,
      data: hps.SearchStrategy[hps.DataObject],
  ):
    self.gmm_test(m, k, n, data)

  # NOTE: Run fewer tests with interpret mode. We just want to sanity check that
  # changes do not break running these kernels with interpret=True.
  @parameterized.parameters(*GROUPED_MATMUL_TESTS[0:1])
  @hp.given(hps.data())
  def test_gmm_interpret(
      self,
      m: int,
      k: int,
      n: int,
      data: hps.SearchStrategy[hps.DataObject],
  ):
    self.gmm_test(
        m,
        k,
        n,
        data=data,
        interpret=True,
    )

  @parameterized.parameters(*GROUPED_MATMUL_TESTS)
  @hp.given(hps.data())
  def test_gmm_sharded_groups(
      self,
      m: int,
      k: int,
      n: int,
      data: hps.SearchStrategy[hps.DataObject],
  ):
    num_groups, group_stride = data.draw(group_strategy())
    lhs_dtype, rhs_dtype, out_dtype = (
        data.draw(hps.sampled_from([jnp.float32, jnp.bfloat16]))
        for _ in range(3)
    )

    lhs = random_dense(self.rng(), (m, k), lhs_dtype, limit=1)
    rhs = random_dense(self.rng(), (num_groups, k, n), rhs_dtype, limit=1)
    group_sizes = data.draw(group_sizes_strategy(m=m, num_groups=num_groups))

    @jax.jit
    def run_sharded_gmm(lhs, rhs, group_sizes, cotangent):
      out, shard_vjpfun = jax.vjp(
          partial(mblx.gmm, preferred_element_type=out_dtype),
          lhs,
          rhs[0:group_stride],
          group_sizes,
      )
      vjpfuns = [shard_vjpfun]
      for group_offset in range(group_stride, num_groups, group_stride):
        out, shard_vjpfun = jax.vjp(
            lambda lhs, rhs, group_sizes, out, go=group_offset: mblx.gmm(
                lhs,
                rhs,
                group_sizes,
                out_dtype,
                group_offset=jnp.array(go, dtype=jnp.int32),
                existing_out=out,
            ),
            lhs,
            rhs[group_offset : group_offset + group_stride],
            group_sizes,
            out,
        )
        vjpfuns.append(shard_vjpfun)

      shard_grad_lhs, shard_grad_rhs, *_ = vjpfuns[0](cotangent)
      grad_lhs = shard_grad_lhs
      grad_rhs = [shard_grad_rhs]
      for i in range(len(vjpfuns) - 1):
        shard_grad_lhs, shard_grad_rhs, *_ = vjpfuns[i + 1](cotangent)
        grad_lhs += shard_grad_lhs
        grad_rhs.append(shard_grad_rhs)
      grad_rhs = jnp.concatenate(grad_rhs, axis=0)

      return out, grad_lhs, grad_rhs

    expected_out, reference_vjpfun = jax.vjp(
        partial(reference_gmm, preferred_element_type=out_dtype),
        lhs,
        rhs,
        tuple(int(x) for x in group_sizes),
    )

    cotangent = random_dense(self.rng(), (m, n), out_dtype, limit=1)
    out, grad_lhs, grad_rhs = run_sharded_gmm(lhs, rhs, group_sizes, cotangent)

    self.assertEqual(out.dtype, out_dtype)
    self.assertEqual(expected_out.dtype, out_dtype)
    atol, rtol = tolerances(lhs_dtype, rhs_dtype, out_dtype)
    self.assert_allclose(out, expected_out, atol=atol, rtol=rtol)

    expected_grad_lhs, expected_grad_rhs, *_ = reference_vjpfun(cotangent)
    self.assert_allclose(grad_lhs, expected_grad_lhs, atol=atol, rtol=rtol)
    self.assert_allclose(grad_rhs, expected_grad_rhs, atol=atol, rtol=rtol)

  @parameterized.named_parameters(*TAIL_ZEROING_TEST_CASES)
  def test_gmm_tail_zeroing(
      self,
      m: int,
      k: int,
      n: int,
      tiling: tuple[int, int, int],
      group_sizes: tuple[int, ...],
      transpose_rhs: bool,
      dtype: jax.typing.DTypeLike,
  ):
    self._assert_tail_zeroing_and_grad(
        m=m,
        k=k,
        n=n,
        tiling=tiling,
        group_sizes=group_sizes,
        transpose_rhs=transpose_rhs,
        dtype=dtype,
        interpret=False,
    )

  def test_gmm_sharded_tail_zeroing(self):
    self._assert_sharded_tail_zeroing(interpret=False)


@jtu.with_config(jax_numpy_dtype_promotion="standard")
@jtu.thread_unsafe_test_class()
class GroupedMatmulInterpretTest(_GroupedMatmulTailCheckMixin, jtu.JaxTestCase):

  def setUp(self):
    if not jtu.test_device_matches(["cpu"]):
      self.skipTest("Interpret tests run on CPU.")
    super().setUp()

  @parameterized.named_parameters(
      *(
          {
              **case,
              "testcase_name": f"{case['testcase_name']}_{mem}",
              "uninitialized_memory": mem,
          }
          for case in TAIL_ZEROING_TEST_CASES
          for mem in ("nan", "zero")
      )
  )
  def test_gmm_tail_zeroing_interpret(
      self,
      m: int,
      k: int,
      n: int,
      tiling: tuple[int, int, int],
      group_sizes: tuple[int, ...],
      transpose_rhs: bool,
      dtype: jax.typing.DTypeLike,
      uninitialized_memory: Literal["nan", "zero"],
  ):
    self._assert_tail_zeroing_and_grad(
        m=m,
        k=k,
        n=n,
        tiling=tiling,
        group_sizes=group_sizes,
        transpose_rhs=transpose_rhs,
        dtype=dtype,
        interpret=pltpu.InterpretParams(
            uninitialized_memory=uninitialized_memory
        ),
    )

  @parameterized.parameters("nan", "zero")
  def test_gmm_sharded_tail_zeroing_interpret(
      self, uninitialized_memory: Literal["nan", "zero"]
  ):
    self._assert_sharded_tail_zeroing(
        interpret=pltpu.InterpretParams(
            uninitialized_memory=uninitialized_memory
        )
    )


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
