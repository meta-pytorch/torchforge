# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import unittest
from unittest.mock import AsyncMock

from apps.grpo.rollout_lifecycle import sample_training_batch


class TestRolloutLifecycle(unittest.IsolatedAsyncioTestCase):
    async def test_drains_batches_after_producers_finish(self):
        producer = asyncio.create_task(asyncio.sleep(0))
        await producer
        sample = AsyncMock(side_effect=["batch", None])
        self.assertEqual(
            await sample_training_batch(sample, 0, [producer]), ("batch", False)
        )
        self.assertEqual(
            await sample_training_batch(sample, 1, [producer]), (None, True)
        )

    async def test_empty_buffer_while_producer_active_is_not_exhaustion(self):
        release = asyncio.Event()
        producer = asyncio.create_task(release.wait())
        sample = AsyncMock(return_value=None)
        try:
            self.assertEqual(
                await sample_training_batch(sample, 0, [producer]), (None, False)
            )
        finally:
            release.set()
            await producer

    async def test_final_write_during_sample_requires_another_sample(self):
        release = asyncio.Event()
        producer = asyncio.create_task(release.wait())

        async def first_sample(**kwargs):
            release.set()
            await producer
            return None

        self.assertEqual(
            await sample_training_batch(first_sample, 0, [producer]), (None, False)
        )
        sample = AsyncMock(return_value="final batch")
        self.assertEqual(
            await sample_training_batch(sample, 0, [producer]), ("final batch", False)
        )

    async def test_failed_producer_is_not_normal_exhaustion(self):
        async def fail():
            raise RuntimeError("rollout failed")

        producer = asyncio.create_task(fail())
        with self.assertRaises(RuntimeError):
            await producer
        self.assertEqual(
            await sample_training_batch(AsyncMock(return_value=None), 0, [producer]),
            (None, False),
        )
