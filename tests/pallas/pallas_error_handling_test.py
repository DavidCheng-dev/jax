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
import traceback

from absl.testing import absltest
from absl.testing import parameterized
import jax
from jax import numpy as jnp
from jax._src import config
from jax._src import test_util as jtu
from jax._src.pallas.mosaic import error_handling
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
import numpy as np


config.parse_flags_with_absl()

LOCATION_TEST_STRING = (
    r'loc("/squeeze"'
    r'(callsite("foo_fn"("third_party/foo.py":104:22) at '
    r'callsite("bar_fn"("third_party/bar.py":115:6) at '
    r'"<module>"("third_party/pallas_error_handling_test.py":181:2'
    r")))))"
)


class PallasErrorHandlingTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if not jtu.test_device_matches(["tpu"]):
      self.skipTest("Test only works on TPU.")

  def test_non_singular_stride(self):
    input_arr = jax.random.uniform(
        jax.random.key(0), (8, 128), dtype=jnp.float32)
    out_shape = jax.ShapeDtypeStruct((8, 16), jnp.float32)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
    )

    @functools.partial(pl.pallas_call, out_shape=out_shape, grid_spec=grid_spec)
    def test_kernel(input_ref, output_ref):
      x = input_ref[:, ::8]
      output_ref[...] = x

    with self.assertRaisesRegex(
        NotImplementedError,
        "Strided load with non-unit stride on the last dimension is not"
        " supported on TPU",
    ):
      test_kernel(input_arr)

  def test_mosaic_error_traceback(self):
    input_arr = jnp.full((8, 128), 7, dtype=jnp.int8)
    out_shape = jax.ShapeDtypeStruct((8, 128), jnp.int8)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
    )

    @functools.partial(pl.pallas_call, out_shape=out_shape, grid_spec=grid_spec)
    def test_kernel(input_ref, output_ref):
      x = input_ref[...] + input_ref[...]
      output_ref[...] = x

    # Test that a Mosaic error is raised. This assert is a guard against
    # underlying changes in Mosaic.
    # If this is fixed in future Mosaic releases we will need to change
    # the test example to force a different error.
    with self.assertRaisesRegex(
        error_handling.MosaicError,
        "Not implemented: Only vector<i16> and vector<i32>",
    ):
      test_kernel(input_arr)

    # Test that the python source is the final frame in the traceback.
    tb_string = ""
    try:
      test_kernel(input_arr)
    except error_handling.MosaicError as e:
      tb_string = traceback.format_tb(e.__traceback__)
      tb_string = "".join(tb_string)
    self.assertEndsWith(tb_string, "x = input_ref[...] + input_ref[...]\n")

    @jax.jit
    def kernel_in_jitted_fn(x):
      return test_kernel(x)

    with self.subTest("inside_jitted_fn"):
      tb_string = ""
      try:
        kernel_in_jitted_fn(input_arr)
      except error_handling.MosaicError as e:
        tb_string = traceback.format_tb(e.__traceback__)
        tb_string = "".join(tb_string)
      self.assertEndsWith(tb_string, "x = input_ref[...] + input_ref[...]\n")

  def test_index_with_f32_verification_error(self):
    input_arr = jax.random.uniform(jax.random.key(0), (2, 2), dtype=jnp.float32)
    out_shape = jax.ShapeDtypeStruct((1, 1), jnp.float32)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=0,
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.VMEM),
        ],
        out_specs=pl.BlockSpec(memory_space=pltpu.SMEM),
    )

    @functools.partial(pl.pallas_call, out_shape=out_shape, grid_spec=grid_spec)
    def test_kernel(input_ref, output_ref):
      idx = input_ref[0, 0]
      output_ref[idx, 0] = input_ref[0, 0]

    # Test that a verification error is raised. This assert is a guard against
    # underlying changes in Pallas lowering.
    # If this is fixed in future Pallas releases we will need to change
    # the test example to force a different error.
    with self.assertRaisesRegex(
        error_handling.VerificationError,
        "must be signless-.*integer-like or memref of signless-integer, "
        "but got 'f32'",
    ):
      test_kernel(input_arr)

    # Test that the python source is the final frame in the traceback.
    tb_string = ""
    try:
      test_kernel(input_arr)
    except error_handling.MosaicError as e:
      tb_string = traceback.format_tb(e.__traceback__)
      tb_string = "".join(tb_string)
    self.assertEndsWith(tb_string, "output_ref[idx, 0] = input_ref[0, 0]\n")

  @parameterized.parameters(
      ((128,), (64,), jnp.float32),
      ((256,), (128,), jnp.bfloat16),
      ((512,), (256,), jnp.int8),
      # block size is not a power of 2
      ((3072,), (384,), jnp.float32),
      ((2304,), (1152,), jnp.float32),
      ((3072,), (768,), jnp.bfloat16),
      ((2560,), (1280,), jnp.bfloat16),
      ((3072,), (1536,), jnp.int8),
  )
  def test_infeasible_1d_block_spec_raises(
      self, total_shape, block_shape, dtype
  ):
    def kernel(x_ref, y_ref):
      y_ref[...] = x_ref[...] * 2

    x = jnp.arange(np.prod(total_shape), dtype=dtype).reshape(total_shape)
    x_spec = pl.BlockSpec(block_shape, lambda *args: args)
    fn = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(total_shape, dtype),
        in_specs=[x_spec],
        out_specs=x_spec,
        grid=tuple(tot // blk for tot, blk in zip(total_shape, block_shape,
                                                  strict=True)),
    )
    with self.assertRaisesRegex(
        ValueError,
        "The Pallas TPU lowering currently requires that rank 1 block shapes",
    ):
      fn(x)

  def test_parse_location_string(self):
    name, frames = error_handling.parse_location_string(LOCATION_TEST_STRING)
    self.assertEqual(name, "/squeeze")
    self.assertLen(frames, 3)
    self.assertEqual(frames[0].func_name, "foo_fn")
    self.assertEqual(frames[0].filename, "third_party/foo.py")
    self.assertEqual(frames[0].lineno, 104)
    self.assertEqual(frames[0].colno, 22)


class PallasStridedAccessLoweringTest(jtu.JaxTestCase):

  def setUp(self):
    super().setUp()
    if not jtu.test_device_matches(["tpu", "cpu"]):
      self.skipTest("Test only works on TPU or CPU.")

  def _lower_pallas(
      self, kernel_fn, in_shape, out_shape, in_specs=None, out_specs=None
  ):
    tpu_dev = jax.sharding.AbstractDevice(
        device_kind="TPU v6e", num_cores=1, platform="tpu"
    )
    with jax.sharding.use_abstract_mesh(
        jax.sharding.AbstractMesh((), (), abstract_device=tpu_dev)
    ):
      kwargs = {}
      if in_specs is not None:
        kwargs["in_specs"] = in_specs
      if out_specs is not None:
        kwargs["out_specs"] = out_specs
      fn = pl.pallas_call(
          kernel_fn,
          out_shape=jax.ShapeDtypeStruct(out_shape, jnp.float32),
          **kwargs,
      )
      return (
          jax.jit(fn)
          .trace(jax.ShapeDtypeStruct(in_shape, jnp.float32))
          .lower(lowering_platforms=("tpu",))
      )

  @parameterized.named_parameters(
      (
          "1d_slice",
          lambda x, o: o.__setitem__(..., x[0::2]),
          (64,),
          (32,),
          "1D reference.*reshape",
          None,
          None,
      ),
      (
          "1d_at_get",
          lambda x, o: o.__setitem__(..., x.at[0::2].get()),
          (64,),
          (32,),
          "1D reference.*reshape",
          None,
          None,
      ),
      (
          "2d_last_dim",
          lambda x, o: o.__setitem__(..., x[:, 0::2]),
          (32, 64),
          (32, 32),
          "last dimension.*reshape",
          None,
          None,
      ),
      (
          "2d_scalar_major_last_dim",
          lambda x, o: o.__setitem__(..., x[0, 0::2]),
          (32, 64),
          (32,),
          "last dimension.*reshape",
          None,
          None,
      ),
      (
          "2d_at_col0_slice",
          lambda x, o: o.__setitem__(..., x.at[:, 0][0::2]),
          (32, 64),
          (16,),
          "1D reference.*reshape",
          None,
          None,
      ),
      (
          "1d_stride0",
          lambda x, o: o.__setitem__(..., x[pl.ds(0, 8, stride=0)]),
          (64,),
          (8,),
          "1D reference.*reshape",
          None,
          None,
      ),
      (
          "2d_last_dim_stride0",
          lambda x, o: o.__setitem__(..., x[:, pl.ds(0, 8, stride=0)]),
          (8, 128),
          (8, 8),
          "last dimension.*reshape",
          None,
          None,
      ),
      (
          "1d_squeezed_major",
          lambda x, o: o.__setitem__(..., x[0::2]),
          (1, 8),
          (4,),
          "last dimension.*reshape",
          [pl.BlockSpec((None, 8), lambda: (0, 0))],
          None,
      ),
      (
          "1d_store",
          lambda x, o: o.__setitem__(slice(0, None, 2), x[...]),
          (32,),
          (64,),
          "Strided store on a 1D reference.*reshape",
          None,
          None,
      ),
      (
          "2d_store_last_dim",
          lambda x, o: o.__setitem__(
              (slice(None), slice(0, None, 2)), x[...]
          ),
          (32, 32),
          (32, 64),
          "Strided store with non-unit stride on the last dimension.*reshape",
          None,
          None,
      ),
      (
          "chained_at_view",
          lambda x, o: o.__setitem__(..., x.at[0::2, :][0]),
          (32, 64),
          (64,),
          "Strided slices of references are unsupported",
          None,
          None,
      ),
  )
  def test_unsupported_strided_access_raises(
      self, kernel_fn, in_shape, out_shape, error_regex, in_specs, out_specs
  ):
    with self.assertRaisesRegex(NotImplementedError, error_regex):
      self._lower_pallas(
          kernel_fn, in_shape, out_shape, in_specs=in_specs, out_specs=out_specs
      )

  @parameterized.named_parameters(
      (
          "2d_major_dim",
          lambda x, o: o.__setitem__(..., x[0::2, :]),
          (32, 64),
          (16, 64),
          None,
          None,
      ),
      (
          "2d_at_major_dim_get",
          lambda x, o: o.__setitem__(..., x.at[0::2, :].get()),
          (32, 64),
          (16, 64),
          None,
          None,
      ),
      (
          "2d_major_dim_idx0",
          lambda x, o: o.__setitem__(..., x[0::2, 0]),
          (32, 64),
          (16,),
          None,
          None,
      ),
      (
          "3d_mid_dim",
          lambda x, o: o.__setitem__(..., x[:, 0::2, :]),
          (4, 32, 64),
          (4, 16, 64),
          None,
          None,
      ),
      (
          "3d_mid_dim_idx0",
          lambda x, o: o.__setitem__(..., x[:, 0::2, 0]),
          (4, 32, 64),
          (4, 16),
          None,
          None,
      ),
      (
          "1d_squeezed_minor",
          lambda x, o: o.__setitem__(..., x[0::2]),
          (8, 1),
          (4,),
          [pl.BlockSpec((8, None), lambda: (0, 0))],
          None,
      ),
      (
          "2d_major_dim_stride0",
          lambda x, o: o.__setitem__(..., x[pl.ds(0, 8, stride=0), :]),
          (8, 128),
          (8, 128),
          None,
          None,
      ),
      (
          "2d_store_major_dim",
          lambda x, o: o.__setitem__((slice(0, None, 2), slice(None)), x[...]),
          (16, 64),
          (32, 64),
          None,
          None,
      ),
      (
          "2d_store_major_dim_idx0",
          lambda x, o: o.__setitem__((slice(0, None, 2), 0), x[...]),
          (16,),
          (32, 64),
          None,
          None,
      ),
      (
          "1d_store_squeezed_minor",
          lambda x, o: o.__setitem__(slice(0, None, 2), x[...]),
          (4,),
          (8, 1),
          None,
          pl.BlockSpec((8, None), lambda: (0, 0)),
      ),
      (
          "workaround_reshape",
          lambda x, o: o.__setitem__(..., x[:, 0]),
          (32, 2),
          (32,),
          None,
          None,
      ),
  )
  def test_supported_strided_access_lowers(
      self, kernel_fn, in_shape, out_shape, in_specs, out_specs
  ):
    lowered = self._lower_pallas(
        kernel_fn, in_shape, out_shape, in_specs=in_specs, out_specs=out_specs
    )
    self.assertIn("custom-call", lowered.as_text("hlo"))


if __name__ == "__main__":
  absltest.main(testLoader=jtu.JaxTestLoader())
