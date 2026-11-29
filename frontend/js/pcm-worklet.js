// AudioWorklet: resample whatever the browser gives (usually 44.1/48 kHz) to 16 kHz mono and post 100 ms Int16 blocks.
class PCM16k extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.buf = [];
    this.out = [];
  }
  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) this.buf.push(ch[i]);
    let n = Math.floor(this.buf.length / this.ratio);
    for (let k = 0; k < n; k++) {
      const a = Math.floor(k * this.ratio), b = Math.max(a + 1, Math.floor((k + 1) * this.ratio));
      let s = 0;
      for (let j = a; j < b; j++) s += this.buf[j];
      this.out.push(s / (b - a));
    }
    this.buf = this.buf.slice(Math.floor(n * this.ratio));
    while (this.out.length >= 1600) {
      const blk = new Int16Array(1600);
      for (let i = 0; i < 1600; i++) blk[i] = Math.max(-1, Math.min(1, this.out[i])) * 32767;
      this.out = this.out.slice(1600);
      this.port.postMessage(blk.buffer, [blk.buffer]);
    }
    return true;
  }
}
registerProcessor("pcm16k", PCM16k);
