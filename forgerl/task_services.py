"""Local durable artifact adapter; external stores can implement the same interface."""
import asyncio
import json
import os
import tempfile
from pathlib import Path
from dataclasses import dataclass
from .pipeline import rollout, normalize

class LocalArtifacts:
    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    async def put(self, key, value):
        if not key.isalnum():
            raise ValueError("invalid artifact key")
        def write():
            fd, tmp = tempfile.mkstemp(dir=self.root)
            try:
                with os.fdopen(fd, "w") as f:
                    json.dump(value, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, self.root / (key + ".json"))
            finally:
                if os.path.exists(tmp):
                    os.unlink(tmp)
        await asyncio.to_thread(write)
        return key

    async def get(self, key):
        if not key.isalnum():
            raise ValueError("invalid artifact key")
        return await asyncio.to_thread(lambda: json.loads((self.root / (key + ".json")).read_text()))

@dataclass
class Services:
    artifacts: LocalArtifacts
    rollout: object = rollout
    normalize: object = normalize
