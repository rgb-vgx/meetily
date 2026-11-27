use anyhow::{Context, Result};
use serde_json::json;
use std::io::{self, Read, Write};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

const SAMPLE_RATE: usize = 16_000;
const FRAME_SAMPLES: usize = 1_600; // 100 ms
const PRE_ROLL_FRAMES: usize = 2; // 200 ms before speech onset
const END_SILENCE_FRAMES: usize = 7; // 700 ms hangover
const MAX_SEGMENT_SAMPLES: usize = SAMPLE_RATE * 15;
const MIN_SEGMENT_SAMPLES: usize = SAMPLE_RATE / 2; // 500 ms

struct Args {
    model: String,
    language: Option<String>,
    threads: i32,
    use_gpu: bool,
}

fn parse_args() -> Result<Args> {
    let mut model = None;
    let mut language = Some("auto".to_string());
    let mut threads = 4i32;
    let mut use_gpu = cfg!(feature = "cuda");

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--model" => model = it.next(),
            "--language" => language = it.next(),
            "--threads" => {
                threads = it.next().and_then(|v| v.parse().ok()).unwrap_or(4);
            }
            "--cpu" => use_gpu = false,
            "--gpu" => use_gpu = true,
            "--help" | "-h" => {
                println!(
                    "Usage: whisper-helper --model <ggml.bin> [--language auto|vi|en] \
                     [--threads N] [--cpu]\n\
                     stdin: raw float32 little-endian mono 16 kHz PCM\n\
                     stdout: JSONL transcripts"
                );
                std::process::exit(0);
            }
            other => anyhow::bail!("unknown argument: {other}"),
        }
    }

    let model = model.context("--model is required")?;
    let language = language.filter(|value| !value.is_empty() && value != "auto");

    Ok(Args {
        model,
        language,
        threads,
        use_gpu,
    })
}

fn emit_error(message: &str) {
    let line = json!({"type": "error", "message": message});
    println!("{line}");
    let _ = io::stdout().flush();
    eprintln!("[whisper-helper] {message}");
}

fn flush_stdout() {
    let _ = io::stdout().flush();
}

fn rms(frame: &[f32]) -> f64 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum: f64 = frame.iter().map(|s| (*s as f64) * (*s as f64)).sum();
    (sum / frame.len() as f64).sqrt()
}

fn is_hallucination(text: &str) -> bool {
    let normalized = text
        .trim()
        .trim_matches(|c: char| c.is_ascii_punctuation() || c.is_whitespace())
        .to_lowercase();

    if normalized.is_empty() {
        return true;
    }

    const KNOWN: &[&str] = &[
        "thank you",
        "thanks for watching",
        "thank you for watching",
        "thanks for watching!",
        "please subscribe",
        "subscribe to my channel",
        "i'm going to go",
        "[blank_audio]",
        "[silence]",
        "(silence)",
    ];

    KNOWN.contains(&normalized.as_str()) || !text.chars().any(|c| c.is_alphanumeric())
}

struct Segmenter<'a> {
    ctx: &'a WhisperContext,
    language: Option<String>,
    threads: i32,
    in_speech: bool,
    silence_frames: usize,
    trigger_frames: usize,
    noise_floor: f64,
    buffer: Vec<f32>,
    pre_roll: Vec<Vec<f32>>,
    segment_start_sample: u64,
    processed_samples: u64,
    next_id: u64,
}

impl<'a> Segmenter<'a> {
    fn new(ctx: &'a WhisperContext, args: &Args) -> Self {
        Self {
            ctx,
            language: args.language.clone(),
            threads: args.threads,
            in_speech: false,
            silence_frames: 0,
            trigger_frames: 0,
            noise_floor: 0.0,
            buffer: Vec::new(),
            pre_roll: Vec::new(),
            segment_start_sample: 0,
            processed_samples: 0,
            next_id: 0,
        }
    }

    fn feed_frame(&mut self, frame: &[f32]) {
        let level = rms(frame);
        let threshold = (self.noise_floor * 3.0).max(0.006);
        let loud = level > threshold;

        if !self.in_speech {
            if self.noise_floor == 0.0 {
                self.noise_floor = level.max(0.001);
            } else if !loud {
                self.noise_floor = 0.98 * self.noise_floor + 0.02 * level;
            }

            self.pre_roll.push(frame.to_vec());
            if self.pre_roll.len() > PRE_ROLL_FRAMES {
                self.pre_roll.remove(0);
            }

            if loud {
                self.trigger_frames += 1;
            } else {
                self.trigger_frames = 0;
            }

            if self.trigger_frames >= 2 {
                self.in_speech = true;
                self.silence_frames = 0;
                self.trigger_frames = 0;
                self.buffer.clear();
                for buffered in &self.pre_roll {
                    self.buffer.extend_from_slice(buffered);
                }
                let pre_samples = (self.pre_roll.len().saturating_sub(1) * FRAME_SAMPLES) as u64;
                self.segment_start_sample = self.processed_samples.saturating_sub(pre_samples);
            }
        } else {
            self.buffer.extend_from_slice(frame);
            if loud {
                self.silence_frames = 0;
            } else {
                self.silence_frames += 1;
            }

            let ended = self.silence_frames >= END_SILENCE_FRAMES;
            let too_long = self.buffer.len() >= MAX_SEGMENT_SAMPLES;
            if ended || too_long {
                let trim = if ended {
                    (self.silence_frames * FRAME_SAMPLES).min(self.buffer.len())
                } else {
                    0
                };
                let usable = self.buffer.len() - trim;
                if usable >= MIN_SEGMENT_SAMPLES {
                    let start = self.segment_start_sample;
                    let samples = self.buffer[..usable].to_vec();
                    self.transcribe(&samples, start);
                }
                self.in_speech = false;
                self.silence_frames = 0;
                self.trigger_frames = 0;
                self.buffer.clear();
                self.pre_roll.clear();
            }
        }

        self.processed_samples += FRAME_SAMPLES as u64;
    }

    fn flush(&mut self) {
        if self.in_speech && self.buffer.len() >= MIN_SEGMENT_SAMPLES {
            let start = self.segment_start_sample;
            let samples = self.buffer.clone();
            self.transcribe(&samples, start);
        }
        self.in_speech = false;
        self.buffer.clear();
        self.pre_roll.clear();
    }

    fn transcribe(&mut self, samples: &[f32], start_sample: u64) {
        let mut params = FullParams::new(SamplingStrategy::BeamSearch {
            beam_size: 2,
            patience: 1.0,
        });
        params.set_language(self.language.as_deref());
        params.set_translate(false);
        params.set_no_timestamps(false);
        params.set_print_special(false);
        params.set_print_progress(false);
        params.set_print_realtime(false);
        params.set_print_timestamps(false);
        params.set_suppress_blank(true);
        params.set_suppress_non_speech_tokens(true);
        params.set_n_threads(self.threads);

        let mut state = match self.ctx.create_state() {
            Ok(state) => state,
            Err(error) => {
                emit_error(&format!("create whisper state failed: {error}"));
                return;
            }
        };

        // whisper.cpp rejects inputs shorter than 1 s. Pad short utterances
        // with silence so short answers ("Ok", "Vâng") are not dropped.
        let mut padded: Vec<f32>;
        let input: &[f32] = if samples.len() < SAMPLE_RATE {
            padded = samples.to_vec();
            padded.resize(SAMPLE_RATE, 0.0);
            &padded
        } else {
            samples
        };

        if let Err(error) = state.full(params, input) {
            emit_error(&format!("whisper full failed: {error}"));
            return;
        }

        let count = state.full_n_segments().unwrap_or(0);
        let base = start_sample as f64 / SAMPLE_RATE as f64;

        for index in 0..count {
            let text = state
                .full_get_segment_text_lossy(index)
                .unwrap_or_default();
            let text = text.trim();
            if text.is_empty() || is_hallucination(text) {
                continue;
            }

            let t0 = state.full_get_segment_t0(index).unwrap_or(0) as f64 * 0.01;
            let t1 = state.full_get_segment_t1(index).unwrap_or(0) as f64 * 0.01;
            self.next_id += 1;

            let line = json!({
                "type": "asr",
                "id": self.next_id,
                "start": base + t0,
                "end": base + t1,
                "text": text,
            });
            println!("{line}");
            flush_stdout();
        }
    }
}

fn run() -> Result<()> {
    let args = parse_args()?;

    let context_params = WhisperContextParameters {
        use_gpu: args.use_gpu,
        ..Default::default()
    };
    let context = WhisperContext::new_with_params(&args.model, context_params)
        .context("failed to load whisper model")?;

    let model_name = std::path::Path::new(&args.model)
        .file_name()
        .map(|name| name.to_string_lossy().to_string())
        .unwrap_or_else(|| args.model.clone());
    println!(
        "{}",
        json!({"type": "ready", "model": model_name, "gpu": args.use_gpu})
    );
    flush_stdout();

    let mut segmenter = Segmenter::new(&context, &args);

    // Read stdin on a dedicated thread so a slow transcription never blocks the
    // audio pipe; the bounded channel gives ~50 s of headroom before backpressure.
    let (frame_tx, frame_rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(500);
    std::thread::spawn(move || {
        let stdin = io::stdin();
        let mut reader = stdin.lock();
        let mut bytes = [0u8; FRAME_SAMPLES * 4];
        let mut carry: Vec<u8> = Vec::with_capacity(FRAME_SAMPLES * 4);
        let mut pending: Vec<f32> = Vec::with_capacity(FRAME_SAMPLES * 2);

        loop {
            let read = match reader.read(&mut bytes) {
                Ok(0) => break,
                Ok(n) => n,
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            };

            carry.extend_from_slice(&bytes[..read]);
            let complete = carry.len() / 4 * 4;
            for chunk in carry[..complete].chunks_exact(4) {
                pending.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            carry.drain(..complete);

            while pending.len() >= FRAME_SAMPLES {
                let frame: Vec<f32> = pending.drain(..FRAME_SAMPLES).collect();
                if frame_tx.send(frame).is_err() {
                    return;
                }
            }
        }
    });

    while let Ok(frame) = frame_rx.recv() {
        segmenter.feed_frame(&frame);
    }

    segmenter.flush();
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        emit_error(&error.to_string());
        std::process::exit(1);
    }
}
