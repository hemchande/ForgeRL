"""Process-scoped task registry and bounded asynchronous dispatcher."""
import asyncio
from dataclasses import dataclass
from typing import Callable

@dataclass(frozen=True)
class TaskSpec:
    handler: Callable
    concurrency: int
    timeout: float

class Registry:
    def __init__(self):
        self.tasks = {}

    def register(self, name, concurrency=1, timeout=600):
        if concurrency < 1 or timeout <= 0:
            raise ValueError("invalid task limits")
        def decorate(fn):
            if name in self.tasks or not asyncio.iscoroutinefunction(fn):
                raise ValueError("duplicate task or non-async handler")
            self.tasks[name] = TaskSpec(fn, concurrency, timeout)
            return fn
        return decorate

class Dispatcher:
    def __init__(self, registry, services, enabled, concurrency=8):
        if concurrency < 1 or not set(enabled) <= registry.tasks.keys():
            raise ValueError("invalid dispatcher configuration")
        self.services = services
        self.specs = {name: registry.tasks[name] for name in enabled}
        self.slots = {name: asyncio.Semaphore(s.concurrency) for name,s in self.specs.items()}
        self.global_slots = asyncio.Semaphore(concurrency)

    async def dispatch(self, name, payload):
        spec = self.specs[name]
        async with self.slots[name], self.global_slots:
            return await asyncio.wait_for(spec.handler(payload, self.services), spec.timeout)
