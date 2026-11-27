class PCM16KProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    const rate =
      typeof sampleRate === 'number' && Number.isFinite(sampleRate) && sampleRate > 0
        ? sampleRate
        : 48000;
    let ratio = rate / 16000;
    if (!Number.isFinite(ratio) || ratio <= 0) {
      ratio = 3;
    }

    this.ratio = ratio;
    this.phase = 0;
    this.acc = 0;
    this.count = 0;
    this.block = new Float32Array(1600);
    this.blockLen = 0;
    this.nonFinite = 0;

    this.port.postMessage({ type: 'diag', rate, ratio: this.ratio });
  }

  pushSample(sample) {
    this.block[this.blockLen++] = Number.isFinite(sample) ? sample : 0;
    if (this.blockLen === this.block.length) {
      this.port.postMessage({
        type: 'pcm',
        samples: this.block,
        nonFinite: this.nonFinite,
      });
      this.block = new Float32Array(1600);
      this.blockLen = 0;
    }
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || input.length === 0 || !input[0] || input[0].length === 0) {
      return true;
    }

    const frames = input[0].length;
    const channels = input.length;

    // Box-average resampling keeps the 16 kHz rate without relying on
    // fractional indexing: accumulate input samples and emit one output sample
    // per `ratio` inputs (phase carries the fraction across blocks).
    for (let i = 0; i < frames; i++) {
      let sum = 0;
      for (let c = 0; c < channels; c++) {
        const value = input[c][i];
        if (Number.isFinite(value)) {
          sum += value;
        } else {
          this.nonFinite += 1;
        }
      }

      this.acc += channels > 0 ? sum / channels : 0;
      this.count += 1;
      this.phase += 1;

      if (this.phase >= this.ratio) {
        this.pushSample(this.acc / this.count);
        this.acc = 0;
        this.count = 0;
        this.phase -= this.ratio;
      }
    }

    return true;
  }
}

registerProcessor('pcm16k', PCM16KProcessor);
