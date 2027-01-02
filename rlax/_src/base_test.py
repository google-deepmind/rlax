# Copyright 2019 DeepMind Technologies Limited. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Unit tests for `base.py`."""

from absl.testing import absltest
from absl.testing import parameterized

import jax
import jax.numpy as jnp
import numpy as np
from rlax._src import base


class OneHotTest(parameterized.TestCase):

  def test_one_hot(self):
    num_classes = 3
    indices = jnp.array(
        [[[1., 2., 3.], [1., 2., 2.]]])
    expected_result = jnp.array([
        [[[0., 1., 0.], [0., 0., 1.], [0., 0., 0.]],
         [[0., 1., 0.], [0., 0., 1.], [0., 0., 1.]]]])
    result = base.one_hot(indices, num_classes)
    np.testing.assert_array_almost_equal(result, expected_result)


class BroadcastTest(parameterized.TestCase):

  @parameterized.parameters(
      ([], [2, 3], [1, 1]),
      ([0], [0, 3], [0, 1]),
      ([1], [1, 2, 3], [1, 1, 1]),
      ([1, 2, 1], [1, 2, 3], [1, 2, 1]),
      ([2, 1, 2], [2, 2, 2, 3], [2, 1, 2, 1]),
      ([1, 2, 4], [1, 2, 4], [1, 2, 4]),
  )
  def test_lhs_broadcasting(
      self, source_shape, target_shape, expected_result_shape):
    source = jnp.ones(shape=source_shape, dtype=jnp.float32)
    target = jnp.ones(shape=target_shape, dtype=jnp.float32)
    expected_result = jnp.ones(shape=expected_result_shape, dtype=jnp.float32)
    result = base.lhs_broadcast(source, target)
    np.testing.assert_array_almost_equal(result, expected_result)

  @parameterized.parameters(
      ((3, 1), (3,)),
      ((1, 1), ()),
      ((1, 1, 1), (1, 1)),
      ((1, 1, 1), (2, 3)),
  )
  def test_lhs_broadcast_rejects_higher_rank(self, source_shape, target_shape):
    source = jnp.ones(source_shape)
    target = jnp.ones(target_shape)
    with self.assertRaisesRegex(ValueError, 'source shape'):
      base.lhs_broadcast(source, target)

  def test_lhs_broadcast_raises(self):
    source = jnp.ones(shape=(1, 2), dtype=jnp.float32)
    target = jnp.ones(shape=(1, 3, 1, 1), dtype=jnp.float32)
    with self.assertRaisesRegex(ValueError, 'source shape'):
      base.lhs_broadcast(source, target)


class ReplaceTest(parameterized.TestCase):

  def setUp(self):
    super().setUp()
    self.data = jnp.array([
        [1, 2, 3, 4, 5, 6],
        [-1, -2, -3, -4, -5, -6]
    ])
    self.replacement = self.data * 10
    self.mask = jnp.array([0, 1])

  def test_replace_masked(self):
    output = base.replace_masked(self.data, self.replacement, self.mask)
    expected_output = jnp.array([
        [1, 2, 3, 4, 5, 6],
        [-10, -20, -30, -40, -50, -60],
    ])
    # Test output.
    np.testing.assert_allclose(output, expected_output)

  @parameterized.parameters(False, True)
  def test_replace_masked_rejects_higher_rank_mask(self, compiled):
    replace_masked = (
        jax.jit(base.replace_masked) if compiled else base.replace_masked
    )
    data = jnp.array([10, 20, 30])
    mask = jnp.array([[1], [0], [1]])

    with self.assertRaisesRegex(ValueError, 'source shape'):
      replace_masked(data, None, mask)

    np.testing.assert_array_equal(
        replace_masked(data, None, mask[:, 0]), jnp.array([0, 20, 0])
    )

  def test_replace_masked_rejects_higher_rank_mask_vmap(self):
    replace_masked = jax.vmap(base.replace_masked, in_axes=(0, None, 0))
    data = jnp.array([[10, 20, 30], [40, 50, 60]])
    mask = jnp.array([[[1], [0], [1]], [[0], [1], [0]]])

    with self.assertRaisesRegex(ValueError, 'source shape'):
      replace_masked(data, None, mask)

    np.testing.assert_array_equal(
        replace_masked(data, None, mask[..., 0]),
        jnp.array([[0, 20, 0], [40, 0, 60]]),
    )

  def test_replace_masked_zeros(self):
    output = base.replace_masked(self.data, None, self.mask)
    expected_output = jnp.array([
        [1, 2, 3, 4, 5, 6],
        [0, 0, 0, 0, 0, 0],
    ])
    # Test output.
    np.testing.assert_allclose(output, expected_output)


if __name__ == '__main__':
  jax.config.update('jax_numpy_rank_promotion', 'raise')
  absltest.main()
