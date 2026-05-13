class PCMPlayerProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.queue = [];
    this.offset = 0;
    this.underrunCount = 0;
    this.hadAudio = false;
    this.framesSinceStats = 0;
    this.port.onmessage = (event) => {
      const data = event.data || {};
      if (data.type === 'reset') {
        this.queue = [];
        this.offset = 0;
        this.underrunCount = 0;
        this.hadAudio = false;
        this.framesSinceStats = 0;
        return;
      }
      if (data.type !== 'pcm' || !data.buffer) {
        return;
      }
      const input = data.buffer instanceof ArrayBuffer ? new Int16Array(data.buffer) : new Int16Array(data.buffer.buffer);
      const samples = new Float32Array(input.length);
      for (let i = 0; i < input.length; i += 1) {
        samples[i] = Math.max(-1, Math.min(1, input[i] / 32768));
      }
      this.queue.push(samples);
      this.hadAudio = true;
    };
  }

  process(inputs, outputs) {
    const output = outputs[0];
    const left = output[0];
    const right = output[1] || left;
    const emptyAtStart = this.queue.length === 0;

    for (let i = 0; i < left.length; i += 1) {
      let sample = 0;
      while (this.queue.length > 0) {
        const head = this.queue[0];
        if (this.offset < head.length) {
          sample = head[this.offset];
          this.offset += 1;
          break;
        }
        this.queue.shift();
        this.offset = 0;
      }
      left[i] = sample;
      if (right !== left) {
        right[i] = sample;
      }
    }
    if (this.hadAudio && emptyAtStart && this.queue.length === 0) {
      this.underrunCount += 1;
    }
    this.framesSinceStats += left.length;
    if (this.framesSinceStats >= sampleRate) {
      this.framesSinceStats = 0;
      this.port.postMessage({
        type: 'stats',
        underrun_count: this.underrunCount,
        queued_buffers: this.queue.length,
      });
    }
    return true;
  }
}

registerProcessor('pcm-player-processor', PCMPlayerProcessor);
