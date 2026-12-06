"""Load shedding: inferences take turns, and a request that waits too long is rejected."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

# Placeholders until the benchmark sets them.
MAX_CONCURRENT_INFERENCES = 1
MAX_WAIT_SECONDS = 10.0
RETRY_AFTER_SECONDS = 5


class ServiceBusy(Exception):
    """No inference slot became free within MAX_WAIT_SECONDS."""


def inference_slots() -> asyncio.Semaphore:
    """Create the slots that inferences take turns on."""
    return asyncio.Semaphore(MAX_CONCURRENT_INFERENCES)


@asynccontextmanager
async def inference_slot(slots: asyncio.Semaphore) -> AsyncGenerator[None]:
    """Hold one slot for an inference, or raise ServiceBusy if none frees up in time."""
    try:
        async with asyncio.timeout(MAX_WAIT_SECONDS):
            await slots.acquire()
    except TimeoutError:
        raise ServiceBusy from None
    try:
        yield
    finally:
        slots.release()
