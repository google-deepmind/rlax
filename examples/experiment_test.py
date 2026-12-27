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
"""Tests for the example training loop."""

from unittest import mock

from absl.testing import absltest
import dm_env
from examples import experiment


class ExperimentTest(absltest.TestCase):

  def test_training_count_survives_resets_and_excludes_evaluation(self):
    agent = mock.Mock()
    agent.initial_actor_state.return_value = 0
    counts = {False: [], True: []}

    def actor_step(params, timestep, state, key, evaluation):
      del params, timestep, key
      counts[evaluation].append(state)
      return mock.Mock(actions=0), state + 1

    agent.actor_step.side_effect = actor_step
    environment = mock.Mock()
    environment.reset.return_value = dm_env.restart(0)
    environment.step.return_value = dm_env.termination(1., 0)
    accumulator = mock.Mock()
    accumulator.is_ready.return_value = False

    experiment.run_loop(
        agent, environment, accumulator, seed=0, batch_size=1,
        train_episodes=3, evaluate_every=1, eval_episodes=2)

    self.assertEqual(counts[False], [0, 1, 2])
    self.assertEqual(counts[True], [0] * 6)


if __name__ == "__main__":
  absltest.main()
