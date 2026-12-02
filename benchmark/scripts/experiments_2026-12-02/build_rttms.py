import json, os, subprocess, sys
from pathlib import Path

ROOT = Path("/mnt/data/work/test/meetily")
CLIPS = ["vi_5spk_overlap_100", "vi_94", "stress10", "ES2011a_300"]
OUT = Path("/tmp/exp_diar")
OUT.mkdir(exist_ok=True)
CLIP_DIR = ROOT / "test/synthetic/diar-bench/clips"
PYAN = "/tmp/pyannote-venv/bin/python"
PYAN_SCRIPT = str(ROOT / "tools/diar-web/diarize_pyannote.py")
NEMO = str(ROOT / "tools/nemo-diar-helper/nemo-diar-helper")
NEMO_MODEL = str(Path.home() / ".local/share/com.meetily.ai/models/diarization/Nemotron-3-Diarization.q8_0.gguf")
LD = str(Path.home() / ".local/share/nemo-speech/lib")

def ref_speakers(clip):
    labels = set()
    for line in (CLIP_DIR / f"{clip}.rttm").read_text().splitlines():
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            labels.add(f[7])
    return len(labels)

def write_rttm(path, clip, segments):
    lines = []
    for seg in segments:
        start = float(seg["start"]); end = float(seg["end"])
        if end <= start:
            continue
        lines.append(f"SPEAKER {clip} 1 {start:.3f} {end-start:.3f} <NA> <NA> {seg['speaker']} <NA> <NA>")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))

def run_pyannote(clip, k):
    proc = subprocess.run([PYAN, PYAN_SCRIPT, "--audio", str(CLIP_DIR / f"{clip}.wav"), "--num-speakers", str(k)],
                          capture_output=True, timeout=900)
    line = next((l for l in proc.stdout.decode().splitlines() if l.startswith("RESULT ")), None)
    if not line:
        raise RuntimeError(proc.stderr.decode()[-300:])
    return json.loads(line[7:])["segments"]

def run_nemo(clip):
    audio = CLIP_DIR / f"{clip}.wav"
    env = dict(os.environ); env["LD_LIBRARY_PATH"] = LD
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, timeout=600).stdout
    proc = subprocess.run([NEMO, "--model", NEMO_MODEL, "--gpu", "0"], input=raw, capture_output=True, env=env, timeout=900)
    segments = None
    for line in proc.stdout.decode().splitlines():
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("type") == "diar" and isinstance(msg.get("segments"), list):
            segments = msg["segments"]
    if segments is None:
        raise RuntimeError(proc.stderr.decode()[-300:])
    return segments

for clip in CLIPS:
    k = ref_speakers(clip)
    print(f"{clip}: ref speakers={k}", flush=True)
    try:
        segs = run_pyannote(clip, k)
        write_rttm(OUT / f"pyannote_{clip}.rttm", clip, segs)
        print(f"  pyannote: {len(segs)} segments, {len({s['speaker'] for s in segs})} speakers", flush=True)
    except Exception as error:
        print(f"  pyannote FAILED: {error}", flush=True)
    try:
        segs = run_nemo(clip)
        write_rttm(OUT / f"nemo_{clip}.rttm", clip, segs)
        print(f"  nemo: {len(segs)} segments, {len({s['speaker'] for s in segs})} speakers", flush=True)
    except Exception as error:
        print(f"  nemo FAILED: {error}", flush=True)
