"""HTTP client for the standalone speaker-embedding service.

Same async interface as :class:`embedding_client.EmbeddingClient` so the
linker does not care whether the model runs in-process or in another
container:

    client = HttpEmbeddingClient("http://meetily-embed:8080")
    ok = await client.start()
    vector = await client.embed(samples)

Protocol: ``POST /embed`` with raw little-endian float32 mono 16 kHz samples
in the body and ``X-Sample-Rate``; the service answers
``{"embedding": [...], "dim": N}``.
"""

from __future__ import annotations

import asyncio
import json
import urllib.error
import urllib.request
from typing import Optional

import numpy as np


class HttpEmbeddingClient:
    def __init__(self, url: str, api_key: str = "", timeout: float = 15.0) -> None:
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/octet-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def start(self, timeout: float = 120.0) -> bool:
        """Wait until the service reports healthy, then reuse it."""
        deadline = asyncio.get_running_loop().time() + timeout
        while True:
            try:
                healthy = await asyncio.to_thread(self._health, min(10.0, timeout))
            except Exception:  # noqa: BLE001 - retry until the deadline
                healthy = False
            if healthy:
                print(f"[linker] embedding service ready url={self.url}", flush=True)
                return True
            if asyncio.get_running_loop().time() >= deadline:
                print(f"[linker] embedding service unavailable url={self.url}", flush=True)
                return False
            await asyncio.sleep(2.0)

    def _health(self, timeout: float) -> bool:
        request = urllib.request.Request(self.url + "/health", method="GET")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
        return payload.get("status") == "ok"

    async def embed(
        self, samples: np.ndarray, timeout: Optional[float] = None
    ) -> Optional[np.ndarray]:
        array = np.asarray(samples, dtype="<f4").reshape(-1)
        if array.size < 1600:
            return None
        try:
            vector = await asyncio.to_thread(
                self._post, array, timeout or self.timeout
            )
            return vector
        except Exception as error:  # noqa: BLE001 - embedding is best effort
            print(f"[linker] embedding request failed: {error}", flush=True)
            return None

    def _post(self, array: np.ndarray, timeout: float) -> Optional[np.ndarray]:
        headers = self._headers()
        headers["X-Sample-Rate"] = "16000"
        request = urllib.request.Request(
            self.url + "/embed",
            data=array.tobytes(),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
        values = payload.get("embedding")
        if not values:
            return None
        vector = np.asarray(values, dtype=np.float32)
        norm = float(np.linalg.norm(vector))
        if norm > 1e-8:
            vector = vector / norm
        return vector

    async def close(self) -> None:
        """Nothing to tear down: the service is shared."""
        return None
