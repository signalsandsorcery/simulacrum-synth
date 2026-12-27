# Simulacrum Synth (`simulacrum-synth`)

> *"Instead of starting with the synth to create patches, start with the patch to create the synth."*

**Simulacrum** is an inverse-compiled synthesizer engine and offline patch foundry built in pure Rust for **Signals & Sorcery Lab**, **Web Lab** (`WEB_INSTRUMENT_ABI_V1` = `0x46574901` WebAssembly `AudioWorklet`), and `.sasplay` (`Minstrel`).

Instead of forcing every external preset into a monolithic 500-parameter synthesizer, Simulacrum separates **offline inverse compilation** (`simulacrum-foundry`) from a **zero-allocation runtime instrument** (`simulacrum-core` + `simulacrum-abi`):

1. **Active MIDI Probing:** Interrogates any hosted target synthesizer patch across pitches (`C2..C5`), velocities & accents (`50, 92, 122`), gate durations, overlapping legato slides, and polyphonic chords—strictly from rendered audio buffers.
2. **Direct Spectral & Envelope Extraction:** Analytically extracts de-pitched single-cycle harmonic wavetable trajectories (`[Early, Mid, Sustain]`), amplitude/brightness ADSR envelopes, monophonic legato glide vs. polyphony, and stereo width.
3. **Bi-Level Neuro-Symbolic Compilation:**
   - **Outer Loop (Symbolic Architect):** Synthesizes candidate `PatchSpec` micro-synth topologies (`wavetable_zdf_hybrid`, `mono_acid_diode_303`, `fm_4op_harmonic_ep`, `fm_4op_metallic_bell`, `analog_dual_poly_ob`) and mutates the winning graph using spectral/transient residual forensics (`BodyEq`, `TransientExciter`).
   - **Inner Loop (Parallel Continuous Solver):** Optimizes only the active `16..18` smooth continuous parameters per candidate topology using `rayon`-parallelized `SEP-CMA-ES` + Coordinate Polish with analytical loudness projection.
4. **Lean Pure-Rust & WebAssembly Runtime:** Exports compiled `PatchSpec` JSON files (~2–8 KB each, zero copyrighted samples, zero ML runtime dependencies) playable identically in native Rust and WebAssembly `AudioWorklet`.

---

## Crates

| Crate | Description |
| :--- | :--- |
| `crates/simulacrum-core` | `#![forbid(unsafe_code)]`, realtime-safe composable synth engine (mip-mapped 2D harmonic wavetables, dual PolyBLEP VA oscillators, 4-operator FM with feedback, nonlinear ZDF SVF/Ladder/Acid-Diode filters, curved envelopes, mono-legato slide/accent circuits, 3-band `BodyEq`, `Overdrive`, stereo BBD `Chorus`, `Delay`, 4-ch Householder FDN `Reverb`, and 8 MIDI CC Macros). |
| `crates/simulacrum-abi` | Exports Signals & Sorcery `WEB_INSTRUMENT_ABI_V1` (`0x46574901`) as both a native shared library (`.so`/`.dylib`) and a `wasm32-unknown-unknown` WebAssembly module (`web/simulacrum_headless.worklet.mjs`). |
| `crates/simulacrum-foundry` | Cross-platform `TargetOracle` loader, 6-part Diagnostic MIDI Probe Suite, Log-ERB / Multi-Resolution STFT perceptual analyzer, Bi-Level Inverse Compiler, and held-out musical sequence validator (`simulacrum` CLI). |

---

## Quickstart (macOS & Linux)

### 1. Build & Run the Cross-Synth Validation Benchmark
`scripts/build-oracles.sh` clones and compiles three distinct external C++ synthesizer engines (`Open303` TB-303 Acid, `MSFA` 6-Operator FM, and `OB-Xf` Polyphonic Virtual Analog) into `target/oracles/` as headless native shared libraries (`.dylib` on macOS, `.so` on Linux), then benchmarks blind inverse compilation evaluated on **held-out musical MIDI sequences**:

```bash
./scripts/build-oracles.sh
cargo test --workspace
cargo build --release --workspace
./target/release/simulacrum benchmark
```

Outputs:
- Compiled `PatchSpec` library in `patches/*.json`
- Held-out A/B WAV renders in `target/validation/audio/`
- Full objective perceptual metrics table in `target/validation/VALIDATION_REPORT.md`

### 2. Clone Any Installed macOS / Linux VST3 or AudioUnit Patch
On macOS (or Linux), you can point `simulacrum compile` at any installed `.vst3` or `.component` AudioUnit instrument (Serum, Diva, Surge XT, Vital, etc.) using `Summoner` or the included `pedalboard` bridge (`uv pip install pedalboard`):

```bash
chmod +x ./scripts/pedalboard_vst_oracle.py
cargo run --release -p simulacrum-foundry -- compile \
  --name "Transmuted Brass" \
  --category "Brass" \
  --oracle-cmd ./scripts/pedalboard_vst_oracle.py \
  --preset "/Library/Audio/Plug-Ins/VST3/Surge XT.vst3::/path/to/preset.fxp" \
  --out-patch patches/transmuted_brass.json \
  --out-renders target/ab_renders
```

### 3. Build WebAssembly Module for Signals & Sorcery Web Lab

```bash
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown -p simulacrum-abi
```

The resulting module (`target/wasm32-unknown-unknown/release/simulacrum_abi.wasm`) implements `WEB_INSTRUMENT_ABI_V1` (`0x46574901`).

---

## License

MIT License — see [`LICENSE`](LICENSE).
