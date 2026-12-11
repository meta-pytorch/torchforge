# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import unittest
from unittest.mock import AsyncMock

from apps.grpo.task_supervision import supervise_training_tasks


class TestTrainingSupervision(unittest.IsolatedAsyncioTestCase):
    async def test_trainer_failure_propagates_after_cleanup(self):
        stop = asyncio.Event()
        cleanup = AsyncMock()
        failure = RuntimeError("trainer failed")

        async def train():
            raise failure

        with self.assertRaises(RuntimeError) as ctx:
            await supervise_training_tasks(
                asyncio.create_task(train()),
                [asyncio.create_task(stop.wait())],
                stop,
                cleanup,
            )
        self.assertIs(ctx.exception, failure)
        cleanup.assert_awaited_once()

    async def test_rollout_failure_propagates_after_cleanup(self):
        stop = asyncio.Event()
        cleanup = AsyncMock()
        failure = ValueError("rollout failed")

        async def rollout():
            raise failure

        with self.assertRaises(ValueError) as ctx:
            await supervise_training_tasks(
                asyncio.create_task(stop.wait()),
                [asyncio.create_task(rollout())],
                stop,
                cleanup,
            )
        self.assertIs(ctx.exception, failure)
        cleanup.assert_awaited_once()

    async def test_successful_training_cancels_stuck_rollout(self):
        stop = asyncio.Event()
        cleanup = AsyncMock()
        stuck = asyncio.create_task(asyncio.Event().wait())
        await supervise_training_tasks(
            asyncio.create_task(asyncio.sleep(0)),
            [stuck],
            stop,
            cleanup,
            timeout=0.01,
        )
        self.assertTrue(stuck.cancelled())
        cleanup.assert_awaited_once()

    async def test_cancellation_is_not_reported_as_success(self):
        stop = asyncio.Event()
        cleanup = AsyncMock()
        training = asyncio.create_task(asyncio.Event().wait())
        supervisor = asyncio.create_task(
            supervise_training_tasks(training, [], stop, cleanup)
        )
        await asyncio.sleep(0)
        supervisor.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await supervisor
        cleanup.assert_awaited_once()

    async def test_training_failure_survives_cleanup_failure(self):
        stop = asyncio.Event()
        cleanup_error = ValueError("cleanup failed")
        cleanup = AsyncMock(side_effect=cleanup_error)
        failure = RuntimeError("trainer failed")

        async def train():
            raise failure

        with self.assertRaises(RuntimeError) as ctx:
            await supervise_training_tasks(
                asyncio.create_task(train()), [], stop, cleanup
            )
        self.assertIs(ctx.exception, failure)
        self.assertIs(ctx.exception.__cause__, cleanup_error)
