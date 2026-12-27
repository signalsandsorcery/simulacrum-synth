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
| `crates/simulacrum-core` | `#![forbid(unsafe_code)]`, realtime-safe composable synth engine (mip-mapped 2D harmonic wavetables, dual PolyBLEP VA oscillators, 4-operator FM with feedback, nonlinear ZDF SVF/Ladder/Acid-Diode filters with feedback HPF, 2x-oversampled 17-knot `NonlinearWaveshaper`, curved envelopes, mono-legato slide/accent circuits, 3-band `BodyEq`, `Overdrive`, stereo BBD `Chorus`, `Delay`, 4-ch Householder FDN `Reverb`, 8 MIDI CC Macros, and Signals & Sorcery 24/44 category taxonomy + SHA-256 provenance). |
| `crates/simulacrum-abi` | Exports Signals & Sorcery `WEB_INSTRUMENT_ABI_V1` (`0x46574901`) as both a native shared library (`.so`/`.dylib`) and a `wasm32-unknown-unknown` WebAssembly module (`web/simulacrum_headless.worklet.mjs`). |
| `crates/simulacrum-foundry` | Cross-platform `TargetOracle` loader, persistent native macOS VST3 host daemon (`simulacrum-vst3-daemon` supporting `.fxp`, `.h2p`, `.vital`, `.nksf`, `.vstpreset`), Diagnostic MIDI Probe Suite (with LFO/vibrato/tempo-sync extraction), Log-ERB / Multi-Resolution STFT perceptual analyzer, Bi-Level Inverse Compiler, two-tier deduplicating batch crawler (`simulacrum crawl` + `simulacrum merge-libraries`), and held-out musical sequence validator (`simulacrum` CLI). |
| `library/` | Unified **3,369-preset** QA-verified Simulacrum library (`preset-manifest.json` + `desktop-category-manifest.json` + `patches/*.json`, 28 MB total) inverse-compiled across **Xfer Serum**, **Surge XT** (S&S curated + Factory), **u-he Diva** (Factory + Expansions), **Vital**, **OB-Xf**, **MSFA DX7**, and **Open303**, covering **24/24** official S&S preset categories and **44/44** Desktop `-Low`/`-Hi` register buckets (`1.68 dB` mean held-out MR-STFT, `0.960` mean timbre cosine similarity, `3,369/3,369` verified through `simulacrum_abi.wasm`). |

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

### 2. Batch-Import & Deduplicate External Preset Banks (`simulacrum crawl` & `merge-libraries`)
Crawl an entire preset folder (`.fxp`, `.h2p`, `.vital`, `.nksf`, `.vstpreset`, `.dx7`, `.syx`, `.json`) directly against a native macOS `.vst3` instrument via `simulacrum-vst3-daemon` (`./scripts/build-vst3-daemon.sh`), automatically mapping presets to Signals & Sorcery's 24 `OFFICIAL_PRESET_CATEGORIES` + 44 `-Low`/`-Hi` Desktop register buckets + Web `InstrumentType` track roles, gating on held-out musical sequences, and deduplicating incremental re-imports via two-tier signatures (`source_sha256` pre-probe + `afp1` acoustic fingerprint post-probe):

```bash
./scripts/build-vst3-daemon.sh

./target/release/simulacrum crawl \
  --synth "Serum" \
  --vst3 "/Library/Audio/Plug-Ins/VST3/Serum.vst3" \
  --bank-dir "/Library/Audio/Presets/Xfer Records/Serum Presets/Presets" \
  --out-library library

# Or merge multiple parallel per-synth/per-shard staging crawls deterministically:
./target/release/simulacrum merge-libraries \
  --inputs target/stage_surge,target/stage_serum,target/stage_diva,target/stage_vital \
  --out-library library
```

Or compile a single patch directly (`simulacrum compile`):

```bash
chmod +x ./scripts/pedalboard_vst_oracle.py
cargo run --release -p simulacrum-foundry -- compile \
  --name "Transmuted Brass" \
  --synth "Surge XT" \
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
