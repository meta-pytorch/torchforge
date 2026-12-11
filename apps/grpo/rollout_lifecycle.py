# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


async def sample_training_batch(sample, training_step, rollout_tasks):
    """Return a batch and whether no future eligible batch can arrive."""
    # Snapshot before the RPC: a producer can append its final batch while
    # an earlier sample request is in flight. Only a sample started after all
    # producers finished successfully can establish permanent exhaustion.
    producers_finished = all(
        task.done() and not task.cancelled() and task.exception() is None
        for task in rollout_tasks
    )
    batch = await sample(curr_policy_version=training_step)
    return batch, batch is None and producers_finished
