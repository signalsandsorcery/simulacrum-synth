// Standalone zero-dependency Browser AudioWorkletProcessor for Simulacrum (`simulacrum_abi.wasm`).
// Drop this file + `simulacrum_abi.wasm` into any web app to play compiled PatchSpec JSONs directly.

class SimulacrumStandaloneProcessor extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.ready = false;
    this.handle = 0;
    this.ex = null;
    this.ptrL = 0;
    this.ptrR = 0;

    const wasmBytes = options?.processorOptions?.wasmBytes;
    if (wasmBytes) {
      this._initWasm(wasmBytes);
    }

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg) return;
      if (msg.type === 'init' && msg.wasmBytes) {
        this._initWasm(msg.wasmBytes);
      } else if (msg.type === 'preset' && this.ready) {
        this._loadPreset(msg.bytes);
      } else if (msg.type === 'midi' && this.ready) {
        this.ex.wasm_synth_midi_event(this.handle, msg.status & 0xff, msg.data1 & 0x7f, msg.data2 & 0x7f);
      }
    };
  }

  async _initWasm(wasmBytes) {
    const { instance } = await WebAssembly.instantiate(wasmBytes, {});
    const ex = instance.exports;
    const alloc = ex.malloc || ex.wasm_synth_alloc;
    this.ex = ex;
    this.handle = ex.wasm_synth_create(sampleRate);
    ex.wasm_synth_set_polyphony(this.handle, 16);
    this.ptrL = alloc(32 * 4);
    this.ptrR = alloc(32 * 4);
    this.ready = true;
    this.port.postMessage({ type: 'ready' });
  }

  _loadPreset(rawBytes) {
    const bytes = rawBytes instanceof Uint8Array ? rawBytes : new Uint8Array(rawBytes);
    const alloc = this.ex.malloc || this.ex.wasm_synth_alloc;
    const free = this.ex.free || this.ex.wasm_synth_free;
    const ptr = alloc(bytes.length);
    new Uint8Array(this.ex.memory.buffer, ptr, bytes.length).set(bytes);
    this.ex.wasm_synth_load_preset(this.handle, ptr, bytes.length);
    free(ptr);
  }

  process(_inputs, outputs) {
    const out = outputs[0];
    if (!out || out.length === 0) return true;
    const outL = out[0];
    const outR = out[1] || out[0];
    if (!this.ready || !this.handle) {
      outL.fill(0);
      if (outR !== outL) outR.fill(0);
      return true;
    }

    // Web Audio quantum is 128 frames = 4 x 32-sample Simulacrum blocks
    for (let offset = 0; offset < outL.length; offset += 32) {
      this.ex.wasm_synth_process_32(this.handle, this.ptrL, this.ptrR);
      const blockL = new Float32Array(this.ex.memory.buffer, this.ptrL, 32);
      const blockR = new Float32Array(this.ex.memory.buffer, this.ptrR, 32);
      const count = Math.min(32, outL.length - offset);
      for (let i = 0; i < count; i++) {
        outL[offset + i] = blockL[i];
        if (outR !== outL) outR[offset + i] = blockR[i];
      }
    }
    return true;
  }
}

registerProcessor('simulacrum-standalone-synth', SimulacrumStandaloneProcessor);
