// AudioWorklet registration wrapper for Simulacrum Synth (WEB_INSTRUMENT_ABI_V1 = 0x46574901)
// Compatible with Signals & Sorcery Web Lab instrument host.

export const WEB_INSTRUMENT_ABI_V1 = 0x46574901;

export async function registerSimulacrumWorklet(wasmBytes) {
  const { instance } = await WebAssembly.instantiate(wasmBytes, {});
  const exports = instance.exports;
  const blockSize = exports.wasm_synth_get_block_size();

  const descriptor = {
    id: "simulacrum-wasm",
    abi: WEB_INSTRUMENT_ABI_V1,
    blockSize,
    exports,
    memory: exports.memory,
  };

  globalThis.webInstruments = globalThis.webInstruments || {};
  globalThis.webInstruments["simulacrum-wasm"] = descriptor;
  return descriptor;
}
