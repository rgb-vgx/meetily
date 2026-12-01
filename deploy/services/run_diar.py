#!/usr/bin/env python3
"""Start ``nemo-speech serve`` using the shared conf.json.

Environment still wins over the file (see tools/diar-web/conf.py), so a
``docker run -e DIAR_DEVICE=cuda`` overrides the mounted configuration.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.environ.get("DIAR_WEB_DIR", "/app/tools/diar-web"))

from conf import apply_conf  # noqa: E402

APPLIED = apply_conf("diar")
if APPLIED:
    print(f"[conf] diar settings: {', '.join(sorted(APPLIED))}", flush=True)

nemo = os.environ.get("NEMO_BIN", "/opt/nemo-speech/bin/nemo-speech")
args = [
    nemo,
    "serve",
    "--host",
    "0.0.0.0",
    "--port",
    os.environ.get("DIAR_PORT", "8080"),
    "--no-ui",
    "--asr-model",
    os.environ.get("ASR_MODEL", ""),
    "--diar-model",
    os.environ.get("DIAR_MODEL", ""),
    "--device",
    os.environ.get("DIAR_DEVICE", "cpu"),
]
if os.environ.get("NEMO_API_KEY"):
    args += ["--api-key", os.environ["NEMO_API_KEY"]]
if os.environ.get("NEMO_VAD_MODEL"):
    args += ["--vad-model", os.environ["NEMO_VAD_MODEL"]]
os.execv(nemo, args)
