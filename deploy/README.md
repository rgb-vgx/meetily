# Deploy: model microservices + ArgoCD

The meeting-note service runs as four containers. The web container keeps no
models; every model call goes over HTTP/WebSocket to a dedicated service, so
each one can scale, restart and be upgraded on its own.

| Service | Image | Role | Calls |
| --- | --- | --- | --- |
| `meetily-web` | `meetily/web:dev` | WebSocket/HTTP server + browser UI, offline orchestration, summary | asr, diar, embed |
| `meetily-asr` | `meetily/asr:dev` | faster-whisper large-v3 offline pass | `POST /v1/transcribe` |
| `meetily-diar` | `meetily/diar:dev` | `nemo-speech serve`: realtime ASR + speaker tags, final diarization | `ws /v1/audio/transcriptions/realtime`, `POST /v1/audio/diarizations` |
| `meetily-embed` | `meetily/embed:dev` | WeSpeaker ResNet34 speaker embeddings | `POST /embed` |

All service configuration lives in one file, [`conf/conf.json`](../conf/conf.json).
Kustomize turns it into the `meetily-conf` ConfigMap and every pod mounts it at
`/etc/meetily/conf.json` (`MEETILY_CONF`). Editing that file and letting ArgoCD
sync is the GitOps override path. Precedence is **environment > conf.json >
built-in defaults**, so `docker run -e ...` and `running.sh` still win.

Layout of the file: `common` (shared), `web`, `asr`, `embed`, `diar`.
The web service selects the microservice path from the `web` section:

```
LIVE_DIAR_MODE=http
LIVE_DIAR_HTTP_READY=1
ASR_STREAM_URL=ws://meetily-diar:8080/v1/audio/transcriptions/realtime
DIARIZATION_URL=http://meetily-diar:8080
OFFLINE_ASR_URL=http://meetily-asr:8080
DIARIZATION_MODE=offline      # final diarization uses full-file geometry
EMBEDDING_URL=http://meetily-embed:8080
```

Empty `OFFLINE_ASR_URL`/`EMBEDDING_URL` falls back to the old local
subprocesses, so `running.sh` on a workstation keeps working unchanged.

The nemo-speech realtime stream ignores `endpointing_ms` for this RNNT model:
it only emits a completed utterance (and therefore speaker tags) when the
client commits. `meetily-web` therefore does its own energy endpointing and
sends `input_audio_buffer.commit` after `ASR_ENDPOINT_SILENCE_SECONDS` (0.6 s)
of silence, once at least `ASR_ENDPOINT_MIN_SPEECH_SECONDS` of speech was
heard. Tune these four `web` keys in `conf/conf.json` if turns split too
eagerly or too late.

## Build images

```bash
docker build -f deploy/docker/web.Dockerfile   -t meetily/web:dev .
docker build -f deploy/docker/asr.Dockerfile   -t meetily/asr:dev .
docker build -f deploy/docker/embed.Dockerfile -t meetily/embed:dev .
docker build -f deploy/docker/diar.Dockerfile  -t meetily/diar:dev .
```

Models are **not** baked into the images:

- `diar`: mounts `~/.local/share/nemo-speech` at `/opt/nemo-speech` and the
  GGUF cache at `/models/nemo-cache`.
- `asr`/`embed`: mount the HuggingFace cache at `/hf` (`HF_HOME=/hf`).

The `diar` image ships a `libcuda.so.1` stub so CPU-only clusters can load the
binary; on GPU nodes the NVIDIA container runtime mounts the real driver over
that path.

## CPU vs GPU

The web service always runs on CPU; the three model services run on the GPU:

| Service | Image (GPU) | Device setting |
| --- | --- | --- |
| asr | `meetily/asr:cuda` (ctranslate2 + cuBLAS/cuDNN wheels) | `OFFLINE_DEVICE=cuda`, `OFFLINE_COMPUTE=float16` |
| embed | `meetily/embed:cuda` (torch cu128, pinned 2.8.0) | `EMBEDDING_DEVICE=cuda` |
| diar | `meetily/diar:dev` (bundled cudart + ggml-cuda) | `DIAR_DEVICE=cuda` |

The cluster has no NVIDIA device plugin, so the pods are `privileged` and
mount the driver library and `/dev/nvidia*` nodes from the k3d node, which is
created with `--gpus all`. If you install the NVIDIA device plugin, drop those
hostPath mounts and use `resources.limits: nvidia.com/gpu: 1` plus
`runtimeClassName: nvidia` instead.

Measured on the RTX 3060 with this setup: 60 s Vietnamese clip transcribed by
large-v3 in 9.9 s (float16 GPU) vs 19.7 s (CPU int8); diar and embedding keep
~1.2 GB and ~0.4 GB resident. Switch back to CPU by setting the three device
keys in `conf/conf.json` to `cpu` and using the `:dev` images for asr/embed.

## Local cluster with ArgoCD (k3d)

Everything below runs without root if your user is in the `docker` group.

```bash
# 1. cluster with the model directories mounted into the node
k3d cluster create meetily \
  --port "127.0.0.1:30443:30443@server:0" \
  --volume "$HOME/.local/share/nemo-speech:/opt/nemo-speech@server:0" \
  --volume "$HOME/.cache/nemo-speech:/models/nemo-cache@server:0" \
  --volume "/mnt/data/cache/huggingface:/hf@server:0" \
  --volume "/mnt/data/meetily-k8s-data:/data@server:0"

# 2. make the locally built images visible to the cluster
k3d image import meetily/web:dev meetily/asr:dev meetily/embed:dev \
  meetily/diar:dev -c meetily

# 3. ArgoCD + the meetily Application (syncs deploy/k8s from Git)
./deploy/argocd/install.sh

# 4. UI
kubectl -n argocd port-forward svc/argocd-server 8090:443
# https://localhost:8090  admin / password printed by install.sh

# 5. meeting-note UI
open http://localhost:30443/
```

Because ArgoCD reads the manifests from Git, commit and push `deploy/` and
`conf/conf.json` before installing the Application. The kustomization reads
`conf/conf.json` from outside its own directory, so ArgoCD needs
`kustomize.buildOptions: --load-restrictor LoadRestrictionsNone` (set by
`deploy/argocd/install.sh`); for a manual render use
`kubectl kustomize --load-restrictor LoadRestrictionsNone deploy/k8s`.

Images referenced as `:dev` are provided by `k3d image import`; for a real
cluster push them to a registry and update the image names in
`deploy/k8s/*.yaml`.

## Public access via Cloudflare Tunnel

The cluster is reachable on two hostnames through a dedicated tunnel (the
existing `hnspl-local` tunnel is untouched):

| Hostname | Target |
| --- | --- |
| `argocd.thuyetmt.io.vn` | `kubectl -n argocd port-forward svc/argocd-server 8090:80` |
| `meetily.thuyetmt.io.vn` | k3d NodePort `127.0.0.1:30443` (web UI) |

```bash
cloudflared tunnel create meetily-k8s
cloudflared tunnel route dns --overwrite-dns meetily-k8s argocd.thuyetmt.io.vn
cloudflared tunnel route dns --overwrite-dns meetily-k8s meetily.thuyetmt.io.vn
cp deploy/tunnel/meetily-k8s.yml.example ~/.cloudflared/meetily-k8s.yml
# edit the tunnel id / credentials path, then:
systemctl --user enable --now cloudflared-meetily.service
```

The tunnel runs as a systemd **user** service
(`~/.config/systemd/user/cloudflared-meetily.service`), so it needs no root;
`loginctl enable-linger` keeps it alive across reboots. ArgoCD's admin password
was rotated after the tunnel went live; put Cloudflare Access in front of
`argocd.thuyetmt.io.vn` if it should not be reachable from the whole internet.

## MSDD (offline >8-speaker pass)

`msdd_diarize.py` needs NeMo 2.6 and a ~7 GB torch stack, so it is not part of
the default deployment. It is still reachable by running the
`speech-diarization-cascade` venv next to the cluster and pointing
`MSDD_PYTHON`/`MSDD_SCRIPT` at it; with `REFINE_DIARIZER=auto` the web service
instead uses the diar service's HTTP final diarization, which was the best
non-MSDD option in the benchmarks.

## Privacy

- Models are mounted read-only; no model download happens on GPU nodes except
  the first ASR/embedding start into `/hf`.
- Audio and transcripts stay in the `/data` volume. The services log request
  paths only, never audio or text.
- Keep the cluster on a private network; the web UI ships with a token file
  (`.token`) and can use TLS via `DIAR_TLS_CERT`/`DIAR_TLS_KEY`.
