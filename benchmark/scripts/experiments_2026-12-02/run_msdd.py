import json, subprocess
from pathlib import Path

ROOT = Path("/mnt/data/work/test/meetily")
CLIPS = ["vi_5spk_overlap_100", "vi_94", "stress10", "ES2011a_300"]
OUT = Path("/tmp/exp_diar")
PYTHON = str(Path.home() / ".local/share/meetily-msdd-venv/bin/python")
SCRIPT = str(ROOT / "tools/diar-web/msdd_diarize.py")
CLIP_DIR = ROOT / "test/synthetic/diar-bench/clips"

def ref_k(clip):
    return len({line.split()[7] for line in (CLIP_DIR/f"{clip}.rttm").read_text().splitlines() if line.startswith("SPEAKER") and len(line.split())>=8})

for clip in CLIPS:
    k = ref_k(clip)
    proc = subprocess.run([PYTHON, SCRIPT, "--audio", str(CLIP_DIR/f"{clip}.wav"), "--num-speakers", str(k)],
                          capture_output=True, timeout=1800)
    line = next((l for l in proc.stdout.decode().splitlines() if l.startswith("RESULT ")), None)
    if not line:
        print(clip, "FAILED", proc.stderr.decode()[-200:], flush=True); continue
    payload = json.loads(line[7:])
    lines = [f"SPEAKER {clip} 1 {s['start']:.3f} {s['end']-s['start']:.3f} <NA> <NA> S{s['speaker']} <NA> <NA>" for s in payload["segments"] if s['end']>s['start']]
    (OUT/f"msdd_{clip}.rttm").write_text("\n".join(lines)+"\n")
    print(clip, "msdd", payload["speakers"], "speakers,", len(payload["segments"]), "segments,", payload.get("elapsed_s"), "s", flush=True)
