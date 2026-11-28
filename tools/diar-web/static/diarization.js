const COLORS = ['#4f8cff', '#2fbf71', '#e0a52b', '#e05a7a', '#9b6cff', '#2bc6d6', '#ef7f3a', '#38b2a3'];
const $ = (id) => document.getElementById(id);
const token = new URLSearchParams(window.location.search).get('token') || '';
const state = { rows: [], duration: 0, speakers: [], audioUrl: null };
let ws = null;
let playerEndTimer = null;

function formatTime(seconds) {
  const total = Math.max(0, Math.floor(Number(seconds) || 0));
  return `${String(Math.floor(total / 60)).padStart(2, '0')}:${String(total % 60).padStart(2, '0')}`;
}

function setStatus(text, isError = false) {
  const node = $('status');
  node.textContent = text || '';
  node.classList.toggle('error', isError);
}

function colorFor(index) {
  return COLORS[index % COLORS.length];
}

function wsUrl(path) {
  const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws';
  return `${scheme}://${window.location.host}${path}${token ? `?token=${encodeURIComponent(token)}` : ''}`;
}

async function decodeTo16k(buffer) {
  const context = new AudioContext();
  const decoded = await context.decodeAudioData(buffer);
  const seconds = Math.min(decoded.duration, 600);
  const frames = Math.max(1, Math.ceil(seconds * 16000));
  const offline = new OfflineAudioContext(1, frames, 16000);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const rendered = await offline.startRendering();
  await context.close();
  return rendered.getChannelData(0);
}

function renderTimeline() {
  const timeline = $('timeline');
  timeline.replaceChildren();
  if (!state.rows.length) {
    timeline.innerHTML = '<div class="empty">Chưa có kết quả.</div>';
    $('axis').hidden = true;
    return;
  }
  state.speakers = [...new Set(state.rows.map((row) => row.speaker))].sort((a, b) => String(a).localeCompare(String(b)));
  state.duration = Math.max(1, ...state.rows.map((row) => row.end));
  for (const [index, speaker] of state.speakers.entries()) {
    const lane = document.createElement('div');
    lane.className = 'lane';
    const label = document.createElement('div');
    label.className = 'lane-label';
    label.textContent = `Speaker ${speaker}`;
    label.style.color = colorFor(index);
    const track = document.createElement('div');
    track.className = 'lane-track';
    for (const row of state.rows.filter((item) => item.speaker === speaker)) {
      const block = document.createElement('div');
      block.className = 'block';
      block.style.background = colorFor(index);
      block.style.left = `${(row.start / state.duration) * 100}%`;
      block.style.width = `${Math.max(0.25, ((row.end - row.start) / state.duration) * 100)}%`;
      block.title = `Speaker ${speaker} · ${row.start.toFixed(2)}–${row.end.toFixed(2)}`;
      track.appendChild(block);
    }
    lane.append(label, track);
    timeline.appendChild(lane);
  }
  $('axis').hidden = false;
  $('axis').firstElementChild.textContent = '00:00';
  $('axis').lastElementChild.textContent = formatTime(state.duration);
}

function playSegment(start, end) {
  const audio = $('player');
  audio.hidden = false;
  if (playerEndTimer) clearTimeout(playerEndTimer);
  audio.currentTime = Math.max(0, start);
  audio.play();
  const duration = Math.max(0.15, end - start);
  playerEndTimer = setTimeout(() => audio.pause(), duration * 1000);
}

function renderSegments() {
  const container = $('segments');
  container.replaceChildren();
  if (!state.rows.length) {
    container.innerHTML = '<div class="empty">Chưa có kết quả.</div>';
    return;
  }
  state.rows.forEach((row, index) => {
    const line = document.createElement('div');
    line.className = 'segment';

    const time = document.createElement('div');
    time.className = 'time';
    time.textContent = `${row.start.toFixed(1)}–${row.end.toFixed(1)}s`;

    const play = document.createElement('button');
    play.textContent = '▶';
    play.title = 'Nghe segment này';
    play.addEventListener('click', () => playSegment(row.start, row.end));

    const pred = document.createElement('div');
    pred.className = 'pred';
    pred.textContent = `Speaker ${row.speaker}`;
    pred.style.color = colorFor(state.speakers.indexOf(row.speaker));

    const select = document.createElement('select');
    select.title = 'Speaker thật của segment này';
    select.innerHTML = '<option value="">Speaker thật…</option>' +
      ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'].map((x) => `<option>${x}</option>`).join('');
    select.value = row.trueLabel || '';
    select.addEventListener('change', () => { row.trueLabel = select.value; });

    const text = document.createElement('div');
    text.className = 'seg-text';
    text.textContent = row.text || '';

    line.append(time, play, pred, select, text);
    container.appendChild(line);
  });
}

function scoreRows() {
  const labeled = state.rows.filter((row) => row.trueLabel);
  if (labeled.length === 0) {
    setStatus('Hãy nghe và gán speaker thật cho ít nhất một segment trước.', true);
    return;
  }
  const counts = new Map();
  for (const row of labeled) {
    if (!counts.has(row.speaker)) counts.set(row.speaker, new Map());
    const inner = counts.get(row.speaker);
    inner.set(row.trueLabel, (inner.get(row.trueLabel) || 0) + (row.end - row.start));
  }
  const mapping = new Map();
  for (const [speaker, inner] of counts) {
    let best = null;
    for (const [label, weight] of inner) {
      if (!best || weight > best.weight) best = { label, weight };
    }
    mapping.set(speaker, best?.label);
  }
  let correctDuration = 0;
  let totalDuration = 0;
  let correctSegments = 0;
  for (const row of labeled) {
    const duration = row.end - row.start;
    totalDuration += duration;
    if (mapping.get(row.speaker) === row.trueLabel) {
      correctDuration += duration;
      correctSegments += 1;
    }
  }
  const trueSpeakers = new Set(labeled.map((row) => row.trueLabel)).size;
  const predictedSpeakers = new Set(labeled.map((row) => row.speaker)).size;
  const mappingText = [...mapping.entries()].map(([pred, truth]) => `Speaker ${pred} → ${truth}`).join(', ');
  const expected = $('expected').value;
  $('score-card').hidden = false;
  $('score-result').textContent =
    `Accuracy theo thời lượng: ${(correctDuration / totalDuration * 100).toFixed(1)}%\n` +
    `Accuracy theo segment: ${(correctSegments / labeled.length * 100).toFixed(1)}% (${correctSegments}/${labeled.length})\n` +
    `Speaker thật / dự đoán${expected ? ' / dự kiến' : ''}: ${trueSpeakers} / ${predictedSpeakers}${expected ? ` / ${expected}` : ''}\n` +
    `Mapping: ${mappingText}\n` +
    `Đã nghe/gán: ${labeled.length}/${state.rows.length} segment`;
  setStatus('Đã chấm điểm.');
}

function beginRun() {
  $('run').disabled = true;
  $('score').disabled = true;
  $('score-card').hidden = true;
  $('demo').disabled = true;
  $('model').disabled = true;
}

function endRun() {
  $('run').disabled = false;
  $('demo').disabled = false;
  $('model').disabled = false;
}

async function loadModels() {
  const select = $('model');
  if (!token) return;
  try {
    const response = await fetch(`/diarize/models?token=${encodeURIComponent(token)}`);
    if (!response.ok) return;
    const data = await response.json();
    if (!Array.isArray(data.models) || data.models.length === 0) return;
    select.replaceChildren();
    for (const model of data.models) {
      const option = document.createElement('option');
      option.value = model.id;
      option.textContent = model.available
        ? `${model.label} · ${model.note}`
        : `${model.label} · cần cấu hình: ${model.reason}`;
      option.title = model.note || model.reason || '';
      option.dataset.label = model.label;
      select.appendChild(option);
    }
  } catch (error) {
    // Keep the default Nemotron option.
  }
}

function selectedModelLabel() {
  const select = $('model');
  const option = select && select.selectedOptions[0];
  return (option && option.dataset.label) || (option && option.textContent) || 'Nemotron 3 Diarization';
}

async function loadDemoClips() {
  const select = $('demo');
  const placeholder = select.querySelector('option');
  if (!token) {
    placeholder.textContent = 'Demo: cần token trên URL';
    setStatus('Thiếu token: mở trang bằng link có ?token=… rồi thử lại.', true);
    return;
  }
  try {
    const response = await fetch(`/demo/clips?token=${encodeURIComponent(token)}`);
    if (!response.ok) {
      placeholder.textContent = response.status === 403
        ? 'Demo: token không đúng'
        : `Demo: lỗi ${response.status}`;
      return;
    }
    const data = await response.json();
    for (const clip of data.clips || []) {
      const option = document.createElement('option');
      option.value = clip.id;
      option.textContent = `${clip.label} · ${clip.speakers} speaker · ${clip.duration_s}s`;
      option.dataset.speakers = clip.speakers || '';
      select.appendChild(option);
    }
    if (select.options.length === 1) placeholder.textContent = 'Demo: không có clip nào';
  } catch (error) {
    placeholder.textContent = 'Demo: không tải được danh sách';
  }
}

async function startRun(buffer, audioUrl) {
  const expected = $('expected').value;
  const model = $('model').value || 'nemotron';
  const modelLabel = selectedModelLabel();
  setStatus('Đang đọc và resample audio…');
  const samples = await decodeTo16k(buffer);
  if (state.audioUrl) URL.revokeObjectURL(state.audioUrl);
  state.audioUrl = audioUrl;
  $('player').src = audioUrl;
  $('player').hidden = false;

  state.rows = [];
  state.segments = [];
  ws = new WebSocket(wsUrl('/diarize'));
  ws.binaryType = 'arraybuffer';
  ws.onopen = () => {
    ws.send(JSON.stringify({ type: 'start', model }));
    for (let offset = 0; offset < samples.length; offset += 3200) {
      ws.send(samples.slice(offset, offset + 3200).buffer);
    }
    ws.send(JSON.stringify({ type: 'stop' }));
  };
  ws.onmessage = (event) => {
    let message;
    try { message = JSON.parse(event.data); } catch (error) { return; }
    if (message.type === 'status') {
      setStatus(message.stage === 'processing'
        ? `Đang chạy ${modelLabel}…`
        : message.stage);
    } else if (message.type === 'error') {
      const raw = message.message || 'Diarization failed';
      setStatus(/gated repo|401/.test(raw)
        ? 'pyannote cần HF_TOKEN hợp lệ (đã accept điều khoản model) hoặc model đã cache trên máy.'
        : raw, true);
      endRun();
    } else if (message.type === 'diarization') {
      state.rows = (message.segments || []).map((segment) => ({
        start: Number(segment.start) || 0,
        end: Number(segment.end) || 0,
        speaker: segment.speaker,
        trueLabel: '',
        text: '',
      }));
      state.duration = message.duration_s || Math.max(0, ...state.rows.map((row) => row.end));
      renderTimeline();
      renderSegments();
      const expectedLabel = expected ? ` (dự kiến ${expected})` : '';
      $('summary').textContent =
        `${message.model_label || modelLabel} · ${message.speakers} speaker${expectedLabel} · ` +
        `${state.rows.length} segment · ${(state.duration || 0).toFixed(1)}s`;
      setStatus('Chạy xong. Nghe từng segment, gán speaker thật rồi bấm Chấm điểm.');
      endRun();
      $('score').disabled = false;
      ws.close();
    }
  };
  ws.onerror = () => {
    setStatus('Không kết nối được diarization WebSocket. Kiểm tra lại token trên URL.', true);
    endRun();
  };
}

async function runDiarization() {
  const file = $('file').files && $('file').files[0];
  if (!file) {
    setStatus('Chọn file audio hoặc một clip demo trước.', true);
    return;
  }
  beginRun();
  try {
    const buffer = await file.arrayBuffer();
    await startRun(buffer, URL.createObjectURL(file));
  } catch (error) {
    setStatus(`Không đọc được audio: ${error.message || error}`, true);
    endRun();
  }
}

async function runDemo(clipId) {
  if (!clipId) return;
  const option = $('demo').selectedOptions[0];
  if (option && option.dataset.speakers) $('expected').value = option.dataset.speakers;
  beginRun();
  setStatus('Đang tải clip demo…');
  try {
    const response = await fetch(
      `/demo/audio/${encodeURIComponent(clipId)}?token=${encodeURIComponent(token)}`,
    );
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const buffer = await response.arrayBuffer();
    const audioUrl = URL.createObjectURL(new Blob([buffer], { type: 'audio/wav' }));
    await startRun(buffer, audioUrl);
  } catch (error) {
    setStatus(`Không tải được clip demo: ${error.message || error}`, true);
    endRun();
    $('demo').value = '';
  }
}

$('run').addEventListener('click', () => { void runDiarization(); });
$('score').addEventListener('click', scoreRows);
$('demo').addEventListener('change', (event) => { void runDemo(event.target.value); });
$('model').addEventListener('change', () => {
  state.rows = [];
  state.segments = [];
  renderTimeline();
  renderSegments();
  $('score').disabled = true;
  $('score-card').hidden = true;
  setStatus(`Model: ${selectedModelLabel()} — chọn file hoặc demo để chạy.`);
});
$('file').addEventListener('change', () => {
  $('demo').value = '';
  state.rows = [];
  renderTimeline();
  renderSegments();
  $('score').disabled = true;
  $('score-card').hidden = true;
  setStatus('Đã chọn file. Bấm Chạy diarization.');
});
void loadModels();
void loadDemoClips();
const backLink = $('back-link');
if (backLink) backLink.href = `/${window.location.search}`;
