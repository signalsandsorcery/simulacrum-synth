#!/usr/bin/env node
// Smoke test for `simulacrum_abi.wasm` (WEB_INSTRUMENT_ABI_V1 = 0x46574901).
// Instantiates the compiled WebAssembly module, loads every compiled PatchSpec in `patches/*.json`,
// drives MIDI chords & CCs, and verifies non-zero finite stereo audio output.

import fs from "node:fs";
import path from "node:path";
import url from "node:url";

const __dirname = path.dirname(url.fileURLToPath(import.meta.url));
const repoRoot = path.resolve(__dirname, "..");
const wasmPath = path.join(
  repoRoot,
  "target/wasm32-unknown-unknown/release/simulacrum_abi.wasm"
);

if (!fs.existsSync(wasmPath)) {
  console.error(`Missing Wasm binary at ${wasmPath}`);
  process.exit(1);
}

const wasmBytes = fs.readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const ex = instance.exports;

const blockSize = ex.wasm_synth_get_block_size();
if (blockSize !== 32) {
  throw new Error(`Expected ABI blockSize 32, got ${blockSize}`);
}

const alloc = ex.malloc || ex.wasm_synth_alloc;
const free = ex.free || ex.wasm_synth_free;

const handle = ex.wasm_synth_create(48000.0);
if (!handle) {
  throw new Error("wasm_synth_create returned null");
}
ex.wasm_synth_set_polyphony(handle, 16);

const ptrL = alloc(blockSize * 4);
const ptrR = alloc(blockSize * 4);

const patchesDir = path.join(repoRoot, "patches");
const patchFiles = fs.existsSync(patchesDir)
  ? fs.readdirSync(patchesDir).filter((f) => f.endsWith(".json")).sort()
  : [];

console.log(
  `==> Smoke-testing simulacrum_abi.wasm (${(wasmBytes.length / 1024).toFixed(1)} KB) across ${patchFiles.length} compiled patches...`
);

for (const file of patchFiles) {
  const jsonBytes = fs.readFileSync(path.join(patchesDir, file));
  const bufPtr = alloc(jsonBytes.length);
  new Uint8Array(ex.memory.buffer, bufPtr, jsonBytes.length).set(jsonBytes);
  const ok = ex.wasm_synth_load_preset(handle, bufPtr, jsonBytes.length);
  free(bufPtr);
  if (!ok) {
    throw new Error(`wasm_synth_load_preset failed for ${file}`);
  }

  // Trigger a 2-note interval and render 40 blocks (1280 samples)
  ex.wasm_synth_midi_event(handle, 0x90, 48, 112);
  ex.wasm_synth_midi_event(handle, 0x90, 60, 96);

  let energy = 0;
  for (let b = 0; b < 40; b++) {
    ex.wasm_synth_process_32(handle, ptrL, ptrR);
    const viewL = new Float32Array(ex.memory.buffer, ptrL, blockSize);
    const viewR = new Float32Array(ex.memory.buffer, ptrR, blockSize);
    for (let i = 0; i < blockSize; i++) {
      if (!Number.isFinite(viewL[i]) || !Number.isFinite(viewR[i])) {
        throw new Error(`Non-finite sample in ${file}`);
      }
      energy += viewL[i] * viewL[i] + viewR[i] * viewR[i];
    }
  }
  ex.wasm_synth_midi_event(handle, 0xb0, 120, 0); // All Sound Off
  const rms = Math.sqrt(energy / (40 * blockSize * 2));
  if (rms < 1e-4) {
    throw new Error(`Silent output on ${file} (rms=${rms})`);
  }
  console.log(`    [OK] ${file.padEnd(34)} -> Wasm RMS = ${rms.toFixed(4)}`);
}

free(ptrL);
free(ptrR);
ex.wasm_synth_destroy(handle);
console.log("==> All WebAssembly WEB_INSTRUMENT_ABI_V1 checks PASSED.");
