class SpeechPcmProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.frame = new DataView(new ArrayBuffer(4096));
    this.offset = 0;
    this.active = true;
    this.port.onmessage = ({ data }) => {
      if (data === "flush" && this.active) {
        this.active = false;
        if (this.offset > 0) {
          this.sendFrame();
        }
        this.port.postMessage({ type: "flushed" });
      }
    };
  }

  sendFrame() {
    const buffer = this.offset === this.frame.byteLength
      ? this.frame.buffer
      : this.frame.buffer.slice(0, this.offset);
    this.port.postMessage({ type: "audio", buffer }, [buffer]);
    this.frame = new DataView(new ArrayBuffer(4096));
    this.offset = 0;
  }

  process(inputs) {
    if (!this.active) {
      return false;
    }
    const samples = inputs[0]?.[0];
    if (!samples) {
      return true;
    }
    for (const value of samples) {
      const sample = Math.max(-1, Math.min(1, value));
      this.frame.setInt16(this.offset, sample * (sample < 0 ? 32768 : 32767), true);
      this.offset += 2;
      if (this.offset === this.frame.byteLength) {
        this.sendFrame();
      }
    }
    return true;
  }
}

registerProcessor("speech-pcm", SpeechPcmProcessor);
