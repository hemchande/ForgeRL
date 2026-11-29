import asyncio
import tempfile
import unittest
from forgerl.task_runtime import Registry, Dispatcher
from forgerl.task_services import LocalArtifacts

class RuntimeTests(unittest.IsolatedAsyncioTestCase):
    async def test_limits(self):
        registry = Registry()
        active = peak = 0
        @registry.register("work", concurrency=2)
        async def work(payload, services):
            nonlocal active, peak
            active += 1
            peak = max(peak,active)
            await asyncio.sleep(.01)
            active -= 1
            return payload
        d = Dispatcher(registry,None,["work"],concurrency=3)
        self.assertEqual(await asyncio.gather(*(d.dispatch("work",i) for i in range(8))),list(range(8)))
        self.assertEqual(peak,2)
        with self.assertRaises(KeyError):
            await d.dispatch("missing",{})
    async def test_artifacts(self):
        with tempfile.TemporaryDirectory() as root:
            store = LocalArtifacts(root)
            await store.put("abc",{"reward":1})
            self.assertEqual(await store.get("abc"),{"reward":1})
            with self.assertRaises(ValueError):
                await store.get("../bad")
    async def test_timeout(self):
        r = Registry()
        @r.register("slow",timeout=.01)
        async def slow(payload,services):
            await asyncio.sleep(1)
        d = Dispatcher(r,None,["slow"])
        with self.assertRaises(TimeoutError):
            await d.dispatch("slow",{})
