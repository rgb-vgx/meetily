const COLORS = [
  '#4f8cff', '#2fbf71', '#e0a52b', '#e05a7a',
  '#9b6cff', '#2bc6d6', '#ef7f3a', '#38b2a3',
];

const $ = (id) => document.getElementById(id);
const token = new URLSearchParams(window.location.search).get('token') || '';

const state = {
  diar: [],
  asr: [],
  refined: [],
  partial: null,
  drafts: [],
  ready: new Set(),
  whisperSkipped: false,
  startedAt: null,
  timer: null,
  bytesSent: 0,
  lastAudioAt: 0,
  level: 0,
  pointedAtNoAudio: false,
  workletRate: 0,
  workletRatio: 0,
  nonFinite: 0,
  demoAsrCount: 0,
  lastAsrAt: 0,
  browserAudioProcessing: true,
};

let audioStarted = false;
let diagnosticsTimer = null;
let demoMode = false;
let demoAudioStarted = false;
let demoTimer = null;
let uploadMode = false;
let uploadStarted = false;
let uploadSamples = null;
let uploadOffset = 0;
let uploadTimer = null;
let uploadSpeed = 2;
let uploadWaitTimer = null;

let ws = null;
let audioContext = null;
let mediaStream = null;
let workletNode = null;
let demoAudioContext = null;
let demoSource = null;

function formatTime(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  const minutes = String(Math.floor(total / 60)).padStart(2, '0');
  const secs = String(total % 60).padStart(2, '0');
  return `${minutes}:${secs}`;
}

function speakerLabel(speaker, name) {
  return name || (speaker ? `Speaker ${speaker}` : 'Speaker ?');
}

function colorFor(speaker) {
  return COLORS[((speaker || 1) - 1) % COLORS.length];
}

function setStatus(text, isError = false) {
  const status = $('status');
  status.textContent = text;
  status.classList.toggle('error', isError);
}

function setError(text) {
  $('error').textContent = text || '';
}

function startTimer() {
  stopTimer();
  state.timer = setInterval(() => {
    if (!state.startedAt) return;
    $('timer').textContent = formatTime((performance.now() - state.startedAt) / 1000);
  }, 250);
}

function stopTimer() {
  if (state.timer) {
    clearInterval(state.timer);
    state.timer = null;
  }
}

function renderTimeline() {
  const timeline = $('timeline');
  timeline.replaceChildren();

  const segments = (state.diar || []).filter((segment) => segment.speaker);
  const speakers = [...new Set(segments.map((segment) => segment.speaker))].sort((a, b) => a - b);
  $('speaker-count').textContent = `${speakers.length} speaker${speakers.length === 1 ? '' : 's'}`;

  if (speakers.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'empty';
    empty.textContent = 'Chưa phát hiện speaker.';
    timeline.appendChild(empty);
    $('axis').hidden = true;
    return;
  }

  const duration = Math.max(
    1,
    ...segments.map((segment) => segment.end),
    ...state.asr.map((entry) => entry.end),
  );

  for (const speaker of speakers) {
    const lane = document.createElement('div');
    lane.className = 'lane';

    const label = document.createElement('div');
    label.className = 'lane-label';
    const speakerName = segments.find(
      (entry) => entry.speaker === speaker && entry.speaker_name,
    )?.speaker_name;
    label.textContent = speakerLabel(speaker, speakerName);
    label.style.color = colorFor(speaker);

    const track = document.createElement('div');
    track.className = 'lane-track';

    for (const segment of segments.filter((entry) => entry.speaker === speaker)) {
      const block = document.createElement('div');
      block.className = 'block';
      block.style.background = colorFor(speaker);
      block.style.left = `${Math.max(0, (segment.start / duration) * 100)}%`;
      block.style.width = `${Math.max(0.25, ((segment.end - segment.start) / duration) * 100)}%`;
      block.title = `${speakerLabel(segment.speaker, segment.speaker_name)} · ${formatTime(segment.start)} → ${formatTime(segment.end)}`;
      track.appendChild(block);
    }

    lane.append(label, track);
    timeline.appendChild(lane);
  }

  $('axis').hidden = false;
  const axis = $('axis');
  axis.firstElementChild.textContent = '00:00';
  axis.lastElementChild.textContent = formatTime(duration);
}

function renderEntries(container, entries, emptyText) {
  const nearBottom =
    container.scrollTop + container.clientHeight >= container.scrollHeight - 40;

  container.replaceChildren();
  const sorted = [...entries].sort((a, b) => a.start - b.start);

  if (sorted.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'empty';
    empty.textContent = emptyText;
    container.appendChild(empty);
    return;
  }

  for (const entry of sorted) {
    const row = document.createElement('div');
    row.className = 'utterance';
    if (entry.low_confidence) row.classList.add('low-confidence');

    const time = document.createElement('div');
    time.className = 'time';
    time.textContent = formatTime(entry.start);

    const who = document.createElement('div');
    who.className = 'who';
    const badge = document.createElement('span');
    badge.className = 'badge';
    badge.textContent =
      entry.streaming && entry.speaker == null
        ? 'Đang nghe…'
        : speakerLabel(entry.speaker, entry.speaker_name);
    if (entry.speaker) badge.style.color = colorFor(entry.speaker);
    if (entry.speaker_name_score != null) {
      badge.title = `Khớp giọng đã đăng ký · điểm ${entry.speaker_name_score}`;
    }
    who.appendChild(badge);
    if (entry.low_confidence) {
      const warn = document.createElement('span');
      warn.className = 'confidence-warn';
      warn.textContent = 'độ tin cậy thấp';
      warn.title = 'Segment này có thể sai; không được dùng làm căn cứ duy nhất.';
      who.appendChild(warn);
    }
    if (entry.speaker_ambiguous) {
      const amb = document.createElement('span');
      amb.className = 'confidence-warn';
      amb.textContent = 'speaker ?';
      amb.title = 'Từ nằm trong vùng overlap hoặc không đủ overlap với diarization để gán chắc chắn.';
      who.appendChild(amb);
    }

    const text = document.createElement('div');
    text.className = 'text';
    text.textContent = entry.text;

    row.append(time, who, text);
    container.appendChild(row);
  }

  if (nearBottom) {
    container.scrollTop = container.scrollHeight;
  }
}

function renderDrafts() {
  const node = $('draft-list');
  if (!node) return;
  if (!state.drafts.length) {
    node.innerHTML = '<div class="empty">Chưa có bản nháp.</div>';
    return;
  }
  node.replaceChildren();
  for (const draft of state.drafts) {
    const row = document.createElement('div');
    row.className = 'draft-row';
    const time = document.createElement('div');
    time.className = 'time';
    time.textContent = formatTime(draft.start || 0);
    const text = document.createElement('div');
    text.className = 'text';
    text.textContent = draft.text;
    row.append(time, text);
    node.appendChild(row);
  }
  node.scrollTop = node.scrollHeight;
}

function renderRefined() {
  renderEntries($('refined-transcript'), state.refined, 'Chưa có bản refined.');
}

function renderTranscript() {
  const container = $('transcript');
  renderEntries(container, state.asr, 'Chưa có transcript.');
  // Live transcript follows the newest utterance, like a caption feed.
  container.scrollTop = container.scrollHeight;
}

function mergeLiveDiar(segments) {
  if (!Array.isArray(segments) || !segments.length) return;
  const key = (segment) =>
    `${Math.round(Number(segment.start || 0) * 100)}:` +
    `${Math.round(Number(segment.end || 0) * 100)}:` +
    `${segment.speaker}`;
  const current = [...(state.diar || [])];
  for (const segment of segments) {
    if (!segment || segment.speaker == null) continue;
    if (segment.live_id) {
      for (let index = current.length - 1; index >= 0; index -= 1) {
        if (current[index].live_id === segment.live_id) current.splice(index, 1);
      }
    }
    const id = key(segment);
    if (current.some((entry) => key(entry) === id)) continue;
    current.push({
      start: Number(segment.start) || 0,
      end: Number(segment.end) || 0,
      speaker: segment.speaker,
      speaker_name: segment.speaker_name || undefined,
      live_id: segment.live_id,
    });
  }
  state.diar = current.sort((a, b) => a.start - b.start || a.end - b.end);
  renderTimeline();
}

function handleMessage(message) {
  if (message.type === 'status') {
    if (message.stage === 'starting') {
      setStatus('Loading models…');
    } else if (message.stage === 'ready') {
      state.ready.add(message.component);
      setStatus(
        demoMode
          ? 'Starting demo…'
          : state.ready.size >= 2
            ? 'Listening…'
            : `Model ready: ${message.component}`,
      );
      maybeStartAudio();
      maybeStartDemo();
      maybeStartUpload();
    } else if (message.stage === 'summarizing') {
      setStatus('Đang tạo biên bản…');
    } else if (message.stage === 'refining') {
      setStatus(message.message || 'Đang refine offline…');
    } else if (message.stage === 'warning') {
      if (message.component === 'whisper') {
        state.whisperSkipped = true;
        setStatus(demoMode ? 'Starting demo…' : 'Listening… (diarization only)');
        maybeStartAudio();
        maybeStartDemo();
        maybeStartUpload();
      }
      setError(message.message || '');
    }
  } else if (message.type === 'draft') {
    const text = String(message.text || '').trim();
    if (text) {
      const entry = {
        id: message.id,
        start: Number(message.start) || 0,
        end: Number(message.end) || 0,
        text,
        final: Boolean(message.final),
      };
      const last = state.drafts[state.drafts.length - 1];
      if (last && entry.id !== undefined && last.id === entry.id) {
        state.drafts[state.drafts.length - 1] = entry;
      } else {
        state.drafts.push(entry);
        if (state.drafts.length > 30) state.drafts.shift();
      }
      renderDrafts();
    }
  } else if (message.type === 'diar-live') {
    mergeLiveDiar(message.segments);
  } else if (message.type === 'snapshot') {
    state.diar = message.diar || [];
    state.asr = message.asr || [];
    if (
      state.partial &&
      state.asr.some((entry) => entry.end >= (state.partial.start || 0))
    ) {
      state.partial = null;
  state.drafts = [];
  renderDrafts();
    }
    if (demoMode && state.asr.length !== state.demoAsrCount) {
      state.demoAsrCount = state.asr.length;
      state.lastAsrAt = performance.now();
    }
    renderTimeline();
    renderTranscript();
  } else if (message.type === 'refined') {
    state.refined = message.asr || [];
    if (state.partial) {
      state.partial = null;
    }
    if (Array.isArray(message.diar) && message.diar.length) {
      state.diar = message.diar;
      renderTimeline();
    }
    $('refined-card').hidden = false;
    $('refined-meta').textContent = [
      message.backend,
      message.rediarizer ? `diar: ${message.rediarizer}` : '',
      message.recluster && message.recluster.applied
        ? `${message.recluster.mode === 'kmeans' ? `k-means k=${message.recluster.k}` : 'gộp'} ${message.recluster.identities_before}→${message.recluster.identities_after} speaker`
        : '',
      message.speaker_names && Object.keys(message.speaker_names).length
        ? `tên: ${Object.keys(message.speaker_names).length}`
        : '',
      message.elapsed_s ? `${message.elapsed_s}s` : '',
    ].filter(Boolean).join(' · ');
    renderRefined();
    setStatus('Đã refine xong');
  } else if (message.type === 'summary') {
    showSummary(message.content, message.model, message.provider);
    finishDemo('Demo xong — đã tạo biên bản');
  } else if (message.type === 'error') {
    setError(message.message || 'Unknown error');
    setStatus('Error', true);
    if (message.component === 'summary') {
      finishDemo('Demo lỗi khi tạo biên bản');
    }
  }
}

function wsUrl(path = '/ws') {
  const scheme = window.location.protocol === 'https:' ? 'wss' : 'ws';
  const query = token ? `?token=${encodeURIComponent(token)}` : '';
  return `${scheme}://${window.location.host}${path}${query}`;
}

function resetSession() {
  setError('');
  state.diar = [];
  state.asr = [];
  state.refined = [];
  state.partial = null;
  state.ready.clear();
  state.whisperSkipped = false;
  state.bytesSent = 0;
  state.lastAudioAt = 0;
  state.level = 0;
  state.pointedAtNoAudio = false;
  state.workletRate = 0;
  state.workletRatio = 0;
  state.nonFinite = 0;
  state.demoAsrCount = 0;
  state.lastAsrAt = 0;
  audioStarted = false;
  $('meter-fill').style.width = '0%';
  $('diag').textContent = '';
  $('summary-card').hidden = true;
  $('summary-content').textContent = '';
  $('refined-card').hidden = true;
  $('refined-meta').textContent = '';
  renderRefined();
  $('summary-meta').textContent = '';
  renderTimeline();
  renderTranscript();
}

function clearDemoTimer() {
  if (demoTimer) {
    clearInterval(demoTimer);
    demoTimer = null;
  }
}

function expectedSpeakersValue() {
  const node = $('expected-speakers');
  if (!node) return null;
  const value = Number(node.value);
  return Number.isFinite(value) && value >= 1 ? Math.round(value) : null;
}

function contextValue() {
  const node = $('context');
  return node ? node.value.trim() : '';
}

function connectSocket(language) {
  ws = new WebSocket(wsUrl());
  ws.binaryType = 'arraybuffer';

  ws.onopen = () => {
    ws.send(JSON.stringify({
      type: 'config',
      language,
      context: contextValue(),
      expected_speakers: expectedSpeakersValue(),
    }));
    setStatus('Loading models…');
  };

  ws.onmessage = (event) => {
    try {
      handleMessage(JSON.parse(event.data));
    } catch (error) {
      console.warn('bad message', error);
    }
  };

  ws.onerror = () => setStatus('WebSocket error', true);
  ws.onclose = () => {
    ws = null;
    // The server closes after the final snapshot / offline refinement.
    stop(false);
  };
}

function maybeStartAudio() {
  if (demoMode || uploadMode) return;
  if (audioStarted || !ws || ws.readyState !== WebSocket.OPEN) return;
  if (state.ready.size < 2 && !state.whisperSkipped) return;
  audioStarted = true;
  startAudio().catch((error) => {
    setError(`Microphone unavailable: ${error.message || error}`);
    setStatus('Mic error', true);
    stop(false);
  });
}

function maybeStartDemo() {
  if (!demoMode || demoAudioStarted || !ws || ws.readyState !== WebSocket.OPEN) return;
  if (state.ready.size < 2 && !state.whisperSkipped) return;
  demoAudioStarted = true;
  void playDemoAudio();
}

async function playDemoAudio() {
  try {
    const response = await fetch('demo/demo_meeting.wav');
    if (!response.ok) {
      throw new Error(`Không tải được demo audio (${response.status})`);
    }
    const buffer = await response.arrayBuffer();
    const decoded = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(buffer);
    let samples = decoded.getChannelData(0);

    if (decoded.sampleRate !== 16000) {
      const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
      const source = offline.createBufferSource();
      source.buffer = decoded;
      source.connect(offline.destination);
      source.start();
      const rendered = await offline.startRendering();
      samples = rendered.getChannelData(0);
    }

    const total = samples.length;
    let offset = 0;
    const chunk = 1600; // 100 ms at 16 kHz

    // Play the same audio on the local speakers while streaming it into the
    // pipeline, so the demo looks and sounds like a live meeting.
    try {
      demoAudioContext = new AudioContext();
      if (demoAudioContext.state === 'suspended') {
        await demoAudioContext.resume();
      }
      const playback = demoAudioContext.createBuffer(1, samples.length, 16000);
      playback.copyToChannel(samples, 0);
      demoSource = demoAudioContext.createBufferSource();
      demoSource.buffer = playback;
      const gain = demoAudioContext.createGain();
      gain.gain.value = 0.9;
      demoSource.connect(gain);
      gain.connect(demoAudioContext.destination);
      demoSource.start();
    } catch (error) {
      console.warn('demo playback unavailable', error);
      setError('Không phát được audio demo trên loa; vẫn tiếp tục gửi vào pipeline.');
    }

    setStatus('Demo: 00:00 / ' + formatTime(total / 16000));
    demoTimer = setInterval(() => {
      if (!ws || ws.readyState !== WebSocket.OPEN) {
        clearDemoTimer();
        finishDemo('Demo dừng');
        return;
      }
      const end = Math.min(offset + chunk, total);
      const slice = samples.slice(offset, end);
      ws.send(slice.buffer);
      offset = end;
      setStatus('Demo: ' + formatTime(offset / 16000) + ' / ' + formatTime(total / 16000));

      if (offset >= total) {
        clearDemoTimer();
        setStatus('Demo kết thúc — chờ transcript…');
        waitForTranscriptThenSummary();
      }
    }, 100);
  } catch (error) {
    setError(`Demo audio lỗi: ${error.message || error}`);
    finishDemo('Demo lỗi');
  }
}

function waitForTranscriptThenSummary() {
  const started = performance.now();
  const tick = () => {
    if (!demoMode || !ws || ws.readyState !== WebSocket.OPEN) return;
    const idle = performance.now() - (state.lastAsrAt || 0);
    const waited = performance.now() - started;
    if ((state.asr.length > 0 && idle > 4000) || waited > 15000) {
      if (state.asr.length === 0) {
        setError('Demo không tạo được transcript; kiểm tra log server.');
        finishDemo('Demo lỗi');
        return;
      }
      ws.send(JSON.stringify({ type: 'summarize' }));
      setStatus('Đang tạo biên bản…');
      return;
    }
    setTimeout(tick, 500);
  };
  setTimeout(tick, 500);
}

async function decodeFileTo16k(file) {
  const buffer = await file.arrayBuffer();
  const decoded = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(buffer);
  if (decoded.sampleRate === 16000) {
    return decoded.getChannelData(0);
  }
  const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
  const source = offline.createBufferSource();
  source.buffer = decoded;
  source.connect(offline.destination);
  source.start();
  const rendered = await offline.startRendering();
  return rendered.getChannelData(0);
}

async function startUpload(file) {
  if (ws || audioStarted) stop(false);
  resetSession();
  setError('');
  setStatus(`Đang đọc ${file.name}…`);
  let samples;
  try {
    samples = await decodeFileTo16k(file);
  } catch (error) {
    setError(`Không đọc được audio: ${error.message || error}`);
    setStatus('Upload lỗi', true);
    return;
  }
  if (!samples || samples.length < 1600) {
    setError('File quá ngắn hoặc không có âm thanh.');
    setStatus('Upload lỗi', true);
    return;
  }
  uploadMode = true;
  uploadStarted = false;
  uploadSamples = samples;
  uploadOffset = 0;
  const audio = $('upload-audio');
  if (audio) {
    audio.src = URL.createObjectURL(file);
    audio.playbackRate = uploadSpeed;
    if ('preservesPitch' in audio) audio.preservesPitch = true;
  }
  $('start').disabled = true;
  $('demo').disabled = true;
  $('upload').disabled = true;
  $('stop').disabled = false;
  setStatus(`File: 00:00 / ${formatTime(samples.length / 16000)}`);
  connectSocket($('language').value);
}

function maybeStartUpload() {
  if (!uploadMode || uploadStarted || !ws || ws.readyState !== WebSocket.OPEN) return;
  if (state.ready.size < 2 && !state.whisperSkipped) return;
  uploadStarted = true;
  state.startedAt = performance.now();
  startTimer();
  startDiagnostics();
  playUploadAudio();

  uploadTimer = setInterval(() => {
    if (!uploadMode || !ws || ws.readyState !== WebSocket.OPEN) {
      clearInterval(uploadTimer);
      uploadTimer = null;
      return;
    }
    const total = uploadSamples.length;
    const step = 1600 * uploadSpeed;
    const end = Math.min(uploadOffset + step, total);
    ws.send(uploadSamples.slice(uploadOffset, end).buffer);
    state.bytesSent += (end - uploadOffset) * 4;
    uploadOffset = end;
    setStatus(`File: ${formatTime(uploadOffset / 16000)} / ${formatTime(total / 16000)}`);
    if (uploadOffset >= total) {
      clearInterval(uploadTimer);
      uploadTimer = null;
      setStatus('File xong — chờ transcript…');
      waitForUploadTranscript();
    }
  }, 100);
}

function playUploadAudio() {
  const audio = $('upload-audio');
  if (!audio || !audio.src) return;
  audio.playbackRate = uploadSpeed;
  if ('preservesPitch' in audio) audio.preservesPitch = true;
  audio.play().catch((error) => {
    console.warn('upload playback unavailable', error);
  });
}

function stopUploadAudio() {
  const audio = $('upload-audio');
  if (!audio) return;
  audio.pause();
  audio.removeAttribute('src');
  audio.load();
}

function waitForUploadTranscript() {
  const started = performance.now();
  const tick = () => {
    if (!uploadMode) return;
    const idle = performance.now() - (state.lastAsrAt || 0);
    const waited = performance.now() - started;
    if ((state.asr.length > 0 && idle > 4000) || waited > 15000) {
      if (state.asr.length === 0) {
        setError('File không tạo được transcript; kiểm tra log server.');
      }
      stop(true);
      setStatus('Đang refine + tạo biên bản…');
      return;
    }
    uploadWaitTimer = setTimeout(tick, 500);
  };
  uploadWaitTimer = setTimeout(tick, 500);
}

function finishUpload(statusText) {
  if (uploadTimer) {
    clearInterval(uploadTimer);
    uploadTimer = null;
  }
  if (uploadWaitTimer) {
    clearTimeout(uploadWaitTimer);
    uploadWaitTimer = null;
  }
  uploadMode = false;
  uploadStarted = false;
  uploadSamples = null;
  uploadOffset = 0;
  $('upload').disabled = false;
  setStatus(statusText || 'Upload xong');
}

function showSummary(content, model, provider) {
  $('summary-card').hidden = false;
  $('summary-content').textContent = content || '(LLM trả về rỗng)';
  $('summary-meta').textContent = [provider, model].filter(Boolean).join(' · ');
  $('summary-card').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

function stopDemoPlayback() {
  if (demoSource) {
    try {
      demoSource.stop();
    } catch (error) {
      // already stopped
    }
    demoSource = null;
  }
  if (demoAudioContext) {
    demoAudioContext.close().catch(() => {});
    demoAudioContext = null;
  }
}

function finishDemo(statusText) {
  clearDemoTimer();
  stopDemoPlayback();
  demoMode = false;
  demoAudioStarted = false;
  if (ws) {
    try {
      ws.send(JSON.stringify({ type: 'stop' }));
    } catch (error) {
      // ignore
    }
    ws.close();
    ws = null;
  }
  $('start').disabled = false;
  $('stop').disabled = true;
  $('demo').disabled = false;
  setStatus(statusText || 'Demo xong');
  stopTimer();
  stopDiagnostics();
}

function audioConstraints() {
  return {
    channelCount: 1,
    echoCancellation: state.browserAudioProcessing,
    noiseSuppression: state.browserAudioProcessing,
    autoGainControl: state.browserAudioProcessing,
  };
}

async function startAudio() {
  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: audioConstraints(),
  });

  const track = mediaStream.getAudioTracks()[0];
  if (track) {
    track.onended = () => setError('Microphone track ended (device removed or permission revoked).');
    track.onmute = () => setError('Microphone track muted by the browser.');
  }

  audioContext = new AudioContext();
  await audioContext.audioWorklet.addModule('worklet.js');
  if (audioContext.state === 'suspended') {
    await audioContext.resume();
  }

  const source = audioContext.createMediaStreamSource(mediaStream);
  workletNode = new AudioWorkletNode(audioContext, 'pcm16k');
  const mute = audioContext.createGain();
  mute.gain.value = 0;

  source.connect(workletNode);
  workletNode.connect(mute);
  mute.connect(audioContext.destination);

  workletNode.port.onmessage = (event) => {
    const message = event.data;
    if (message && message.type === 'diag') {
      state.workletRate = message.rate;
      state.workletRatio = message.ratio;
      updateDiagnostics();
      return;
    }
    if (!message || message.type !== 'pcm') {
      return;
    }

    const samples = message.samples;
    if (message.nonFinite) {
      state.nonFinite = message.nonFinite;
    }

    let sum = 0;
    for (let i = 0; i < samples.length; i++) {
      sum += samples[i] * samples[i];
    }
    state.level = Math.sqrt(sum / samples.length);
    state.bytesSent += samples.byteLength;
    state.lastAudioAt = performance.now();

    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(samples.buffer);
    }
  };

  state.startedAt = performance.now();
  startTimer();
  startDiagnostics();
  setStatus('Listening…');
}

function startDiagnostics() {
  stopDiagnostics();
  diagnosticsTimer = setInterval(updateDiagnostics, 500);
  updateDiagnostics();
}

function stopDiagnostics() {
  if (diagnosticsTimer) {
    clearInterval(diagnosticsTimer);
    diagnosticsTimer = null;
  }
}

function updateDiagnostics() {
  const track = mediaStream && mediaStream.getAudioTracks ? mediaStream.getAudioTracks()[0] : null;
  const settings = track && track.getSettings ? track.getSettings() : {};
  const ctxState = audioContext ? audioContext.state : 'none';
  const wsState = ws ? ['CONNECTING', 'OPEN', 'CLOSING', 'CLOSED'][ws.readyState] : 'none';
  const sentKb = (state.bytesSent / 1024).toFixed(1);

  const onOff = (value) => (value ? 'on' : 'off');
  $('diag').textContent =
    `secure=${window.isSecureContext} ctx=${ctxState} ws=${wsState} sent=${sentKb}KB ` +
    `level=${state.level.toFixed(3)} sr=${settings.sampleRate || '?'} ch=${settings.channelCount || '?'} ` +
    `track=${track ? (track.muted ? 'muted' : 'live') : 'none'} ` +
    `ns=${onOff(settings.noiseSuppression)} agc=${onOff(settings.autoGainControl)} aec=${onOff(settings.echoCancellation)} ` +
    `wr=${state.workletRate || '?'} ratio=${(state.workletRatio || 0).toFixed(2)} nf=${state.nonFinite || 0}`;

  $('meter-fill').style.width = `${Math.min(100, state.level * 300)}%`;

  if (
    state.startedAt &&
    !uploadMode &&
    !demoMode &&
    state.bytesSent === 0 &&
    performance.now() - state.startedAt > 4000 &&
    !state.pointedAtNoAudio
  ) {
    state.pointedAtNoAudio = true;
    setError(
      'Mic kết nối nhưng không có frame audio nào được gửi (sent=0KB). ' +
        'Kiểm tra diag: ctx phải là "running"; thử Chrome; nếu secure=false thì do cert/HTTP.'
    );
  }
}

async function start() {
  demoMode = false;
  clearDemoTimer();
  resetSession();
  $('start').disabled = true;
  $('stop').disabled = false;
  $('demo').disabled = true;
  setStatus('Connecting…');
  connectSocket($('language').value);
}

async function startDemo() {
  if (demoMode) return;
  demoMode = true;
  demoAudioStarted = false;
  clearDemoTimer();
  resetSession();
  $('start').disabled = true;
  $('stop').disabled = false;
  $('demo').disabled = true;
  setStatus('Connecting demo…');
  connectSocket('vi');
}

function stop(sendStop = true) {
  if (sendStop && ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: 'stop' }));
  }

  if (workletNode) {
    workletNode.port.onmessage = null;
    workletNode.disconnect();
    workletNode = null;
  }
  if (mediaStream) {
    mediaStream.getTracks().forEach((track) => track.stop());
    mediaStream = null;
  }
  if (audioContext) {
    audioContext.close().catch(() => {});
    audioContext = null;
  }
  if (ws) {
    if (sendStop && ws.readyState === WebSocket.OPEN) {
      // Keep the socket open: the server flushes the final segment, runs the
      // optional offline refinement, then closes it.
      $('start').disabled = true;
    } else {
      ws.close();
      ws = null;
    }
  }

  state.startedAt = null;
  state.partial = null;
  clearDemoTimer();
  stopDemoPlayback();
  demoMode = false;
  demoAudioStarted = false;
  if (uploadTimer) {
    clearInterval(uploadTimer);
    uploadTimer = null;
  }
  if (uploadWaitTimer) {
    clearTimeout(uploadWaitTimer);
    uploadWaitTimer = null;
  }
  const wasUploading = uploadMode;
  uploadMode = false;
  uploadStarted = false;
  uploadSamples = null;
  uploadOffset = 0;
  stopUploadAudio();
  $('upload').disabled = false;
  if (wasUploading && !sendStop) {
    setStatus('Upload dừng');
  }
  stopTimer();
  stopDiagnostics();
  $('meter-fill').style.width = '0%';
  $('start').disabled = false;
  $('stop').disabled = true;
  $('demo').disabled = false;
  setStatus(sendStop && ws ? 'Đang hoàn tất…' : 'Stopped');
}

$('start').addEventListener('click', start);
$('stop').addEventListener('click', () => stop(true));
$('demo').addEventListener('click', startDemo);
$('upload').addEventListener('click', () => $('upload-file').click());
$('upload-file').addEventListener('change', (event) => {
  const file = event.target.files && event.target.files[0];
  event.target.value = '';
  if (file) void startUpload(file);
});
$('upload-speed').addEventListener('change', (event) => {
  uploadSpeed = Number(event.target.value) || 2;
  const audio = $('upload-audio');
  if (audio && !audio.paused) audio.playbackRate = uploadSpeed;
});
$('copy-summary').addEventListener('click', async () => {
  const text = $('summary-content').textContent || '';
  try {
    await navigator.clipboard.writeText(text);
    setStatus('Đã copy biên bản');
  } catch (error) {
    const range = document.createRange();
    range.selectNodeContents($('summary-content'));
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    setStatus('Không copy tự động được; đã chọn text để copy tay');
  }
});

function setEnrollStatus(text, isError = false) {
  const node = $('enroll-status');
  node.textContent = text || '';
  node.classList.toggle('error', isError);
}

function renderEnrollList(names) {
  const node = $('enroll-list');
  node.replaceChildren();
  if (!names || names.length === 0) {
    node.textContent = 'Chưa có speaker nào được đăng ký.';
    return;
  }
  const label = document.createElement('span');
  label.textContent = 'Đã đăng ký: ';
  node.appendChild(label);
  for (const name of names) {
    const chip = document.createElement('span');
    chip.className = 'enroll-chip';
    chip.appendChild(document.createTextNode(name));
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'enroll-delete';
    remove.textContent = '×';
    remove.title = `Xóa dữ liệu giọng của ${name}`;
    remove.addEventListener('click', () => { void deleteEnrollment(name); });
    chip.appendChild(remove);
    node.appendChild(chip);
  }
}

function deleteEnrollment(name) {
  if (!window.confirm(`Xóa dữ liệu giọng đã đăng ký của "${name}"?`)) return;
  setEnrollStatus(`Đang xóa ${name}…`);
  const socket = new WebSocket(wsUrl('/enroll'));
  // The server sends the current list on connect; only the second
  // enrollments message is the result of this delete.
  let sawInitialList = false;
  socket.onopen = () => socket.send(JSON.stringify({ type: 'delete', name }));
  socket.onmessage = (event) => {
    let message;
    try { message = JSON.parse(event.data); } catch (error) { return; }
    if (message.type === 'enrollments') {
      if (!sawInitialList) {
        sawInitialList = true;
        return;
      }
      renderEnrollList(message.names);
      setEnrollStatus(`Đã xóa dữ liệu giọng của ${name}.`);
      try { socket.close(); } catch (error) { /* ignore */ }
    } else if (message.type === 'error') {
      setEnrollStatus(message.message || 'Xóa thất bại.', true);
      try { socket.close(); } catch (error) { /* ignore */ }
    }
  };
  socket.onerror = () => setEnrollStatus('Không kết nối được enrollment WebSocket.', true);
}

async function resampleTo16k(file) {
  const data = await file.arrayBuffer();
  const context = new AudioContext();
  const decoded = await context.decodeAudioData(data);
  const seconds = Math.min(decoded.duration, 20);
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

async function sendEnrollment(name, samples) {
  return new Promise((resolve, reject) => {
    const socket = new WebSocket(wsUrl('/enroll'));
    socket.binaryType = 'arraybuffer';
    let settled = false;
    const finish = (error) => {
      if (settled) return;
      settled = true;
      try { socket.close(); } catch (closeError) { /* ignore */ }
      if (error) reject(error); else resolve();
    };
    socket.onopen = () => {
      socket.send(JSON.stringify({ type: 'start', name }));
      socket.send(samples.buffer);
      socket.send(JSON.stringify({ type: 'stop' }));
    };
    socket.onmessage = (event) => {
      let message;
      try { message = JSON.parse(event.data); } catch (error) { return; }
      if (message.type === 'enrollments') {
        renderEnrollList(message.names);
      } else if (message.type === 'status' && message.stage === 'recording') {
        setEnrollStatus(`Đang đăng ký ${message.name}…`);
      } else if (message.type === 'enrolled') {
        setEnrollStatus(`Đã đăng ký ${message.name} (${message.seconds}s, score ${message.score}).`);
        renderEnrollList(message.names);
        finish();
      } else if (message.type === 'error') {
        setEnrollStatus(message.message || 'Đăng ký thất bại.', true);
        finish(new Error(message.message || 'enrollment failed'));
      }
    };
    socket.onerror = () => {
      setEnrollStatus('Không kết nối được enrollment WebSocket.', true);
      finish(new Error('enrollment websocket error'));
    };
    socket.onclose = () => {
      if (!settled) {
        settled = true;
        reject(new Error('enrollment websocket closed'));
      }
    };
  });
}

async function enrollSpeaker() {
  const name = ($('enroll-name').value || '').trim();
  const file = $('enroll-file').files && $('enroll-file').files[0];
  if (!name) {
    setEnrollStatus('Nhập tên người nói trước.', true);
    return;
  }
  if (!file) {
    setEnrollStatus('Chọn file audio mẫu hoặc bấm “Ghi 6 giây”.', true);
    return;
  }
  $('enroll-submit').disabled = true;
  setEnrollStatus('Đang xử lý audio…');
  try {
    const samples = await resampleTo16k(file);
    await sendEnrollment(name, samples);
  } catch (error) {
    setEnrollStatus(`Không đọc/đăng ký được audio: ${error.message || error}`, true);
  } finally {
    $('enroll-submit').disabled = false;
  }
}

const ENROLL_SENTENCES = [
  'Hôm nay tôi tham gia cuộc họp về kế hoạch sản phẩm mới. Tôi phụ trách phần kỹ thuật và sẽ báo cáo tiến độ vào thứ Sáu.',
  'Chúng ta cần kiểm tra chất lượng bản ghi, tên người nói và nội dung tóm tắt trước khi gửi cho khách hàng.',
  'Tôi đang thử nghiệm microphone, âm lượng và độ rõ của giọng nói để hệ thống nhận diện chính xác hơn.',
];

let enrollRecording = false;

async function recordEnrollment() {
  const name = ($('enroll-name').value || '').trim();
  if (!name) {
    setEnrollStatus('Nhập tên người nói trước.', true);
    return;
  }
  if (enrollRecording) return;
  const prompt = ENROLL_SENTENCES[Math.floor(Math.random() * ENROLL_SENTENCES.length)];
  $('enroll-prompt').textContent = `Đọc câu mẫu (hoặc câu bất kỳ) trong 6 giây: “${prompt}”`;
  enrollRecording = true;
  $('enroll-record').disabled = true;
  $('enroll-submit').disabled = true;
  const targetSamples = 6 * 16000;
  const chunks = [];
  let total = 0;
  let stopped = false;
  let timer = null;
  let stream = null;
  let context = null;
  let source = null;
  let node = null;
  let mute = null;

  const stopRecording = async () => {
    if (stopped) return;
    stopped = true;
    if (timer) { clearTimeout(timer); timer = null; }
    try {
      if (node) {
        node.port.onmessage = null;
        node.disconnect();
      }
      if (source) source.disconnect();
      if (mute) mute.disconnect();
      if (stream) stream.getTracks().forEach((track) => track.stop());
      if (context) await context.close();
    } catch (error) { /* ignore cleanup errors */ }
    try {
      const samples = new Float32Array(total);
      let offset = 0;
      for (const chunk of chunks) {
        samples.set(chunk, offset);
        offset += chunk.length;
      }
      if (samples.length < 16000) {
        throw new Error('Chưa ghi đủ 1 giây audio');
      }
      setEnrollStatus(`Đã ghi ${(samples.length / 16000).toFixed(1)}s, đang đăng ký…`);
      await sendEnrollment(name, samples);
    } catch (error) {
      setEnrollStatus(`Ghi/đăng ký thất bại: ${error.message || error}`, true);
    } finally {
      enrollRecording = false;
      $('enroll-record').disabled = false;
      $('enroll-submit').disabled = false;
    }
  };

  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints() });
    context = new AudioContext();
    await context.audioWorklet.addModule('worklet.js');
    if (context.state === 'suspended') await context.resume();
    source = context.createMediaStreamSource(stream);
    node = new AudioWorkletNode(context, 'pcm16k');
    mute = context.createGain();
    mute.gain.value = 0;
    source.connect(node);
    node.connect(mute);
    mute.connect(context.destination);
    node.port.onmessage = (event) => {
      const message = event.data;
      if (!message || message.type !== 'pcm') return;
      chunks.push(new Float32Array(message.samples));
      total += message.samples.length;
      setEnrollStatus(`Đang ghi ${(total / 16000).toFixed(1)} / 6.0 giây…`);
      if (total >= targetSamples) void stopRecording();
    };
    setEnrollStatus('Đang ghi 0.0 / 6.0 giây… Nói tên và một câu ngắn.');
    timer = setTimeout(() => { void stopRecording(); }, 6500);
  } catch (error) {
    setEnrollStatus(`Không mở được micro: ${error.message || error}`, true);
    await stopRecording();
  }
}

function refreshEnrollments() {
  setEnrollStatus('Đang tải danh sách…');
  const socket = new WebSocket(wsUrl('/enroll'));
  socket.onopen = () => socket.send(JSON.stringify({ type: 'list' }));
  socket.onmessage = (event) => {
    let message;
    try { message = JSON.parse(event.data); } catch (error) { return; }
    if (message.type === 'enrollments') {
      renderEnrollList(message.names);
      setEnrollStatus('');
      socket.close();
    } else if (message.type === 'error') {
      setEnrollStatus(message.message || 'Không tải được danh sách.', true);
      socket.close();
    }
  };
  socket.onerror = () => setEnrollStatus('Không kết nối được enrollment WebSocket.', true);
}

$('browser-audio').addEventListener('change', (event) => {
  state.browserAudioProcessing = Boolean(event.target.checked);
  setStatus(event.target.checked ? 'Browser audio processing: ON (restart mic)' : 'Browser audio processing: OFF (restart mic)');
});
state.browserAudioProcessing = $('browser-audio').checked;
$('enroll-submit').addEventListener('click', () => { void enrollSpeaker(); });
$('enroll-record').addEventListener('click', () => { void recordEnrollment(); });
$('enroll-refresh').addEventListener('click', refreshEnrollments);

if (window.location.protocol !== 'https:' && !['localhost', '127.0.0.1'].includes(window.location.hostname)) {
  $('cert-banner').hidden = false;
}

// Keep the access token when moving between the live page and the check page.
const diarizationLink = $('diarization-link');
if (diarizationLink) diarizationLink.href = `diarization.html${window.location.search}`;

const savedSpeakers = localStorage.getItem('meetily.expectedSpeakers');
if (savedSpeakers) $('expected-speakers').value = savedSpeakers;
$('expected-speakers').addEventListener('change', () => {
  localStorage.setItem('meetily.expectedSpeakers', $('expected-speakers').value);
});
const savedContext = localStorage.getItem('meetily.context');
if (savedContext) $('context').value = savedContext;
$('context').addEventListener('change', () => {
  localStorage.setItem('meetily.context', contextValue());
});


refreshEnrollments();
renderTimeline();
renderTranscript();
renderDrafts();
