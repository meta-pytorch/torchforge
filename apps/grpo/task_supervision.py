# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import asyncio
import traceback


async def supervise_training_tasks(
    training_task, rollout_tasks, shutdown_event, shutdown, *, timeout=5
):
    """Stop all workers and preserve a fatal task exception through cleanup."""
    failure = None

    def record_failure(task, name):
        nonlocal failure
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            if failure is None:
                failure = exc
            print(f"ERROR: {name} failed: {type(exc).__name__}: {exc}")
            traceback.print_exception(type(exc), exc, exc.__traceback__)
            shutdown_event.set()

    for i, task in enumerate(rollout_tasks):
        task.add_done_callback(lambda t, i=i: record_failure(t, f"rollout_task_{i}"))
    training_task.add_done_callback(lambda t: record_failure(t, "training_task"))

    try:
        await training_task
    except Exception as exc:
        if failure is None:
            failure = exc
    finally:
        print("Shutting down... (this may take a few seconds)")
        shutdown_event.set()
        try:
            try:
                results = await asyncio.wait_for(
                    asyncio.gather(*rollout_tasks, return_exceptions=True), timeout
                )
            except asyncio.TimeoutError:
                print("Timeout waiting for rollouts; forcing cancellation...")
                for task in rollout_tasks:
                    task.cancel()
                results = await asyncio.gather(*rollout_tasks, return_exceptions=True)
            for task, result in zip(rollout_tasks, results):
                if not task.cancelled() and isinstance(result, Exception):
                    if failure is None:
                        failure = result
        finally:
            try:
                await shutdown()
            except Exception as cleanup_error:
                if failure is not None:
                    raise failure from cleanup_error
                raise

    if failure is not None:
        raise failure
