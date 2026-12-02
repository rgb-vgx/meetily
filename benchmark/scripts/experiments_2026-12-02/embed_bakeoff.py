import json, math, urllib.request, wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
import kaldi_native_fbank as knf
from sklearn.cluster import AgglomerativeClustering
from pyannote.core import Annotation, Segment
from pyannote.metrics.diarization import DiarizationErrorRate

ROOT = Path("/mnt/data/work/test/meetily/test/synthetic/diar-bench/clips")
CLIPS = ["vi_2spk_60", "vi_3spk_90", "vi_4spk_fast_70", "vi_4spk_noisy_90",
         "vi_5spk_overlap_100", "vi_94"]
CHUNK_S = 3.0
MIN_CHUNK_S = 1.2
MAX_PER_SPEAKER = 12
MODELS = {
    "resnet34": {"kind": "http"},
    "resnet293": {"kind": "onnx", "path": "/home/thuyetmt/.cache/huggingface/hub/models--Wespeaker--wespeaker-voxceleb-resnet293-LM/snapshots/6e6bffe5bf3d772a1f143dc6dbfea58a0799ea83/voxceleb_resnet293_LM.onnx"},
    "campplus": {"kind": "onnx", "path": "/tmp/models/campplus.onnx"},
    "redimnet2": {"kind": "onnx", "path": "/tmp/models/redimnet2.onnx"},
}


def read_wav(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0


def fbank(samples):
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = 16000
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.window_type = "povey"
    opts.mel_opts.num_bins = 80
    fbank = knf.OnlineFbank(opts)
    fbank.accept_waveform(16000, samples.astype(np.float32))
    fbank.input_finished()
    frames = [fbank.get_frame(i) for i in range(fbank.num_frames_ready)]
    feats = np.asarray(frames, dtype=np.float32)
    feats = feats - feats.mean(axis=0, keepdims=True)
    return feats


sessions = {}
def embed(model, samples):
    if MODELS[model]["kind"] == "http":
        req = urllib.request.Request("http://127.0.0.1:19092/embed", data=samples.astype("<f4").tobytes(),
                                     method="POST", headers={"Content-Type": "application/octet-stream", "X-Sample-Rate": "16000"})
        with urllib.request.urlopen(req, timeout=30) as r:
            vec = np.asarray(json.load(r)["embedding"], dtype=np.float32)
    else:
        if model not in sessions:
            sessions[model] = ort.InferenceSession(MODELS[model]["path"], providers=["CPUExecutionProvider"])
        sess = sessions[model]
        if model == "redimnet2":
            feed = {"waveform": samples.astype(np.float32)[None, :]}
        else:
            feed = {"feats": fbank(samples)[None, :, :]}
        vec = sess.run(None, feed)[0].reshape(-1)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def utterances(clip):
    ref = {}
    for line in (ROOT / f"{clip}.rttm").read_text().splitlines():
        f = line.split()
        if len(f) >= 8 and f[0] == "SPEAKER":
            ref.setdefault(f[7], []).append((float(f[3]), float(f[3]) + float(f[4])))
    audio = read_wav(ROOT / f"{clip}.wav")
    items = []
    for speaker, spans in ref.items():
        made = 0
        for start, end in spans:
            t = start
            while t < end and made < MAX_PER_SPEAKER:
                chunk_end = min(t + CHUNK_S, end)
                if chunk_end - t >= MIN_CHUNK_S:
                    items.append({"clip": clip, "speaker": speaker, "start": t, "end": chunk_end,
                                  "audio": audio[int(t * 16000):int(chunk_end * 16000)]})
                    made += 1
                t = chunk_end
    return items


def eer(same_scores, diff_scores):
    scores = np.array(same_scores + diff_scores)
    labels = np.array([1] * len(same_scores) + [0] * len(diff_scores))
    order = np.argsort(-scores)
    scores, labels = scores[order], labels[order]
    same_total = labels.sum(); diff_total = len(labels) - same_total
    fn = 0; fp = 0; best = 1.0
    for i, label in enumerate(labels):
        if label == 1: fn += 1
        else: fp += 1
        far = fp / diff_total if diff_total else 0
        frr = (same_total - fn) / same_total if same_total else 0
        best = min(best, (far + frr) / 2)
    return best * 100


all_items = []
for clip in CLIPS:
    all_items.extend(utterances(clip))
print(f"utterances: {len(all_items)}", flush=True)

results = {}
for model in MODELS:
    vectors = [embed(model, item["audio"]) for item in all_items]
    by_speaker = {}
    for item, vec in zip(all_items, vectors):
        key = (item["clip"], item["speaker"])
        by_speaker.setdefault(key, []).append(vec)
    same, diff = [], []
    keys = list(by_speaker)
    rng = np.random.default_rng(7)
    for key in keys:
        vecs = by_speaker[key]
        for i in range(len(vecs)):
            for j in range(i + 1, len(vecs)):
                same.append(float(vecs[i] @ vecs[j]))
    for _ in range(min(4000, len(keys) * 40)):
        a, b = rng.choice(len(keys), size=2, replace=False)
        va = by_speaker[keys[a]][0]; vb = by_speaker[keys[b]][0]
        diff.append(float(va @ vb))
    results[model] = {"eer_pct": round(eer(same, diff), 2), "same_pairs": len(same), "diff_pairs": len(diff)}
    print(f"{model:10} EER {results[model]['eer_pct']:5.2f}%  (same={len(same)}, diff={len(diff)})", flush=True)

    # downstream: utterance clustering with oracle k -> DER
    ders = []
    for clip in CLIPS:
        idx = [i for i, it in enumerate(all_items) if it["clip"] == clip]
        if not idx: continue
        ref_labels = [all_items[i]["speaker"] for i in idx]
        k = len(set(ref_labels))
        if k < 2 or len(idx) < k: continue
        mat = np.stack([vectors[i] for i in idx])
        labels = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(mat)
        hyp = Annotation(uri="x")
        for j, i in enumerate(idx):
            it = all_items[i]
            hyp[Segment(it["start"], it["end"])] = f"C{labels[j]}"
        ref = Annotation(uri="x")
        for line in (ROOT / f"{clip}.rttm").read_text().splitlines():
            f = line.split()
            if len(f) >= 8 and f[0] == "SPEAKER":
                ref[Segment(float(f[3]), float(f[3]) + float(f[4]))] = f[7]
        metric = DiarizationErrorRate(collar=0.25, skip_overlap=False)
        ders.append(metric(ref, hyp))
    results[model]["cluster_der_macro_pct"] = round(sum(ders) / len(ders) * 100, 2) if ders else None
    print(f"{model:10} clustered DER (macro, {len(ders)} clips) {results[model]['cluster_der_macro_pct']}%", flush=True)

Path("/tmp/exp_diar/embed_bakeoff.json").write_text(json.dumps(results, indent=2))
