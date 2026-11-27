"""Async client for the WeSpeaker embedding sidecar."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Optional

import numpy as np


class EmbeddingClient:
    def __init__(
        self,
        python: str,
        helper: str,
        model: str,
        device: str = "cpu",
        backend: str = "auto",
    ) -> None:
        self.python = python
        self.helper = helper
        self.model = model
        self.device = device
        self.backend = backend
        self.proc: Optional[asyncio.subprocess.Process] = None
        self._reader_task: Optional[asyncio.Task] = None
        self._stderr_task: Optional[asyncio.Task] = None
        self._pending: dict[int, asyncio.Future] = {}
        self._next_id = 0
        self._write_lock = asyncio.Lock()
        self._closed = False

    async def start(self, timeout: float = 120.0) -> bool:
        if not Path(self.helper).is_file():
            return False
        self.proc = await asyncio.create_subprocess_exec(
            self.python,
            self.helper,
            "--model",
            self.model,
            "--device",
            self.device,
            "--backend",
            self.backend,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert self.proc.stdout is not None
        try:
            line = await asyncio.wait_for(self.proc.stdout.readline(), timeout=timeout)
        except asyncio.TimeoutError:
            await self.close()
            return False
        try:
            message = json.loads(line.decode("utf-8", "replace"))
        except json.JSONDecodeError:
            message = {}
        if message.get("type") != "ready":
            await self.close()
            return False
        self._reader_task = asyncio.create_task(self._read_loop())
        if self.proc.stderr is not None:
            self._stderr_task = asyncio.create_task(self._drain_stderr())
        print(
            f"[linker] embedding helper ready model={self.model} device={self.device}",
            flush=True,
        )
        return True

    async def _read_loop(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        try:
            async for raw in self.proc.stdout:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    message = json.loads(line)
                except json.JSONDecodeError:
                    continue
                request_id = message.get("id")
                future = self._pending.pop(request_id, None)
                if future is None or future.done():
                    continue
                if "error" in message:
                    future.set_exception(RuntimeError(str(message["error"])))
                else:
                    future.set_result(np.asarray(message.get("embedding", []), dtype=np.float32))
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001
            print(f"[linker] embedding reader failed: {error}", flush=True)
        finally:
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(RuntimeError("embedding helper stopped"))
            self._pending.clear()

    async def _drain_stderr(self) -> None:
        assert self.proc is not None and self.proc.stderr is not None
        try:
            async for raw in self.proc.stderr:
                text = raw.decode("utf-8", "replace").rstrip()
                if text:
                    print(f"[linker] {text}", flush=True)
        except asyncio.CancelledError:
            raise
        except Exception:
            pass

    async def embed(self, samples: np.ndarray, timeout: float = 15.0) -> Optional[np.ndarray]:
        if self.proc is None or self.proc.stdin is None or self._closed:
            return None
        array = np.asarray(samples, dtype="<f4").reshape(-1)
        if array.size < 1600:
            return None
        self._next_id += 1
        request_id = self._next_id
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        payload = {
            "id": request_id,
            "sample_rate": 16000,
            "audio": base64.b64encode(array.tobytes()).decode("ascii"),
        }
        try:
            async with self._write_lock:
                if self.proc.stdin is None or self.proc.stdin.is_closing():
                    return None
                self.proc.stdin.write(
                    (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
                )
                await self.proc.stdin.drain()
            return await asyncio.wait_for(future, timeout=timeout)
        except Exception as error:  # noqa: BLE001
            print(f"[linker] embedding request failed: {error}", flush=True)
            return None
        finally:
            self._pending.pop(request_id, None)

    async def close(self) -> None:
        self._closed = True
        if self._reader_task is not None:
            self._reader_task.cancel()
        if self._stderr_task is not None:
            self._stderr_task.cancel()
        if self.proc is not None:
            if self.proc.stdin is not None:
                try:
                    self.proc.stdin.close()
                except Exception:
                    pass
            try:
                await asyncio.wait_for(self.proc.wait(), timeout=5)
            except asyncio.TimeoutError:
                self.proc.terminate()
                try:
                    await asyncio.wait_for(self.proc.wait(), timeout=3)
                except asyncio.TimeoutError:
                    self.proc.kill()
        for task in (self._reader_task, self._stderr_task):
            if task is not None:
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass
        self.proc = None
        self._reader_task = None
        self._stderr_task = None
