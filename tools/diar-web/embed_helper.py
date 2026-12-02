#!/usr/bin/env python3
"""Speaker embedding sidecar (JSONL over stdin/stdout).

Request:  {"id": 1, "sample_rate": 16000, "audio": "<base64 float32le>"}
Response: {"id": 1, "embedding": [ ... floats ... ]}
          {"id": 1, "error": "..."}

Backends:
  * pyannote:  --model pyannote/wespeaker-voxceleb-resnet34-LM
  * onnx:      --model /path/voxceleb_resnet293_LM.onnx --backend onnx
               (needs onnxruntime + kaldi-native-fbank)
Auto-detects ONNX from a .onnx model path.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys

import numpy as np


def emit(payload: dict) -> None:
    print(json.dumps(payload), flush=True)


def normalize(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    vector = np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(vector))
    if norm > 1e-8:
        vector = vector / norm
    return vector


class PyannoteBackend:
    def __init__(self, model_id: str, device: str) -> None:
        import torch
        from pyannote.audio import Inference, Model

        self.torch = torch
        model = Model.from_pretrained(model_id)
        self.inference = Inference(
            model, window="whole", device=torch.device(device)
        )

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        waveform = self.torch.from_numpy(audio).unsqueeze(0)
        with self.torch.inference_mode():
            embedding = self.inference(
                {"waveform": waveform, "sample_rate": sample_rate}
            )
        return normalize(np.asarray(embedding))


class OnnxWaveformBackend:
    """ONNX speaker model that takes raw 16 kHz waveforms (e.g. ReDimNet2+)."""

    def __init__(self, model_path: str, device: str) -> None:
        import onnxruntime as ort

        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if sample_rate != 16000:
            raise ValueError("waveform backend expects 16 kHz audio")
        feed = {self.input_name: np.asarray(audio, dtype=np.float32)[None, :]}
        vector = self.session.run(None, feed)[0]
        return normalize(np.asarray(vector).reshape(-1))


class OnnxBackend:
    def __init__(self, model_path: str, device: str) -> None:
        import kaldi_native_fbank as knf
        import onnxruntime as ort

        providers = ["CPUExecutionProvider"]
        if device.startswith("cuda") and "CUDAExecutionProvider" in ort.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.knf = knf
        self.options = knf.FbankOptions()
        self.options.frame_opts.samp_freq = 16000
        self.options.frame_opts.dither = 0.0
        self.options.frame_opts.snip_edges = False
        self.options.mel_opts.num_bins = 80

    def embed(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        if sample_rate != 16000:
            raise ValueError(f"unsupported sample_rate {sample_rate}")
        fbank = self.knf.OnlineFbank(self.options)
        fbank.accept_waveform(16000, audio)
        fbank.input_finished()
        frames = fbank.num_frames_ready
        if frames <= 0:
            raise ValueError("audio too short")
        features = np.stack(
            [fbank.get_frame(index) for index in range(frames)]
        ).astype(np.float32)
        features = features - features.mean(axis=0, keepdims=True)
        embedding = self.session.run(None, {"feats": features[None, :, :]})[0][0]
        return normalize(embedding)


def build_backend(args):
    backend = args.backend
    if backend == "auto":
        backend = "onnx" if args.model.lower().endswith(".onnx") else "pyannote"
    if backend == "onnx":
        import onnxruntime as ort

        session = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
        if session.get_inputs()[0].name == "waveform":
            return OnnxWaveformBackend(args.model, args.device), "onnx-waveform"
        return OnnxBackend(args.model, args.device), "onnx"
    if backend == "onnx-waveform":
        return OnnxWaveformBackend(args.model, args.device), "onnx-waveform"
    return PyannoteBackend(args.model, args.device), "pyannote"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="pyannote/wespeaker-voxceleb-resnet34-LM")
    parser.add_argument("--backend", choices=("auto", "pyannote", "onnx", "onnx-waveform"), default="auto")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    backend, backend_name = build_backend(args)
    emit(
        {
            "type": "ready",
            "model": args.model,
            "backend": backend_name,
            "device": args.device,
        }
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            sample_rate = int(request.get("sample_rate", 16000))
            raw = base64.b64decode(request.get("audio", ""))
            audio = np.frombuffer(raw, dtype="<f4").astype(np.float32)
            audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0)
            if audio.size < int(0.20 * sample_rate):
                raise ValueError("audio too short")
            vector = backend.embed(audio, sample_rate)
            emit({"id": request_id, "embedding": vector.tolist()})
        except Exception as error:  # noqa: BLE001 - keep the sidecar alive
            emit({"id": request_id, "error": str(error)})


if __name__ == "__main__":
    main()
