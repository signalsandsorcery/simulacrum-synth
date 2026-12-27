# macOS Handoff & Next-Steps Guide (`simulacrum-synth`)

This document has everything you (or an AI coding agent on your Mac) need to pull down `simulacrum-synth`, audition the current 9-patch cross-synth benchmark on real speakers, point the compiler at macOS VST3/AudioUnit synths, and scale up the patch foundry for **Signals & Sorcery Lab**.

---

## 1. First 5 Minutes on Your Mac (Build, Run, & Listen)

### Prerequisites on macOS (Apple Silicon)
- Xcode Command Line Tools (`xcode-select --install` — provides `clang`, `clang++`, `git`)
- Rust toolchain (`rustup`, plus `rustup target add wasm32-unknown-unknown`)
- Node.js 20+ (optional, for `scripts/smoke-test-wasm.mjs`)
- Python 3.11+ / `uv` (optional, only needed when hosting commercial `.vst3` / `.component` plugins via `pedalboard`)

### Step-by-Step Bring-Up
```bash
git clone https://github.com/signalsandsorcery/simulacrum-synth.git
cd simulacrum-synth

# 1. Compile the 3 headless C++ ground-truth synths (MSFA DX7, Open303, OB-Xf) to macOS .dylibs
./scripts/build-oracles.sh

# 2. Run unit + FFI integration tests and build release binaries + WebAssembly module
cargo test --workspace
cargo build --release --workspace
cargo build --release --target wasm32-unknown-unknown -p simulacrum-abi
node scripts/smoke-test-wasm.mjs

# 3. Run the 9-patch cross-synth blind probe & held-out sequence benchmark
#    (On Apple Silicon M-series, rayon parallelization runs this ~3x faster than the cloud VM)
./target/release/simulacrum benchmark
```

### Instant Blind A/B Listening via macOS `afplay`
The benchmark writes paired held-out musical performances (sequences the optimizer **never** saw during fitting) to `target/validation/audio/`:

```bash
# 1. DX7 6-Op FM Electric Piano ("Crystal Tines") — 0.12 dB MR-STFT / 1.68 dB ERB match:
afplay target/validation/audio/04_fm_crystal_tines_ep_target.wav
afplay target/validation/audio/04_fm_crystal_tines_ep_simulacrum.wav

# 2. Open303 Acid Hollow Square (16-step sequence with overlapping slides & >100 accents):
afplay target/validation/audio/02_acid_hollow_square_target.wav
afplay target/validation/audio/02_acid_hollow_square_simulacrum.wav

# 3. DX7 FM Slap Bass:
afplay target/validation/audio/06_fm_slap_bass_target.wav
afplay target/validation/audio/06_fm_slap_bass_simulacrum.wav

# 4. OB-Xf Polyphonic Analog Marimba & Ensemble Chords:
afplay target/validation/audio/09_obxf_analog_marimba_target.wav
afplay target/validation/audio/09_obxf_analog_marimba_simulacrum.wav
```

---

## 2. Cloning Commercial macOS VST3 & AudioUnit Patches (Serum, Diva, Surge XT, Vital)

On your Mac, any installed `.vst3` (`/Library/Audio/Plug-Ins/VST3/`) or `.component` AudioUnit (`/Library/Audio/Plug-Ins/Components/`) can be probed headlessly at faster-than-realtime speed without opening a DAW.

### Quickest Path (`pedalboard` bridge — already included)
```bash
uv venv .venv
source .venv/bin/activate
uv pip install pedalboard

./target/release/simulacrum compile \
  --name "Velvet Diva Brass" \
  --category "Brass" \
  --oracle-cmd ./.venv/bin/python3 \
  --preset "/Library/Audio/Plug-Ins/VST3/Surge XT.vst3::/path/to/preset.fxp" \
  --out-patch patches/velvet_diva_brass.json \
  --out-renders target/ab_listen
```
*(Tip: If invoking `scripts/pedalboard_vst_oracle.py` directly via `--oracle-cmd ./scripts/pedalboard_vst_oracle.py`, ensure `python3` in `PATH` is the `.venv` Python where `pedalboard` is installed, or update line 1's shebang to `#!/usr/bin/env -S uv run --with pedalboard python3`!)*

---

## 3. Codebase Map (Where Everything Lives)

| File | What It Does |
| :--- | :--- |
| `crates/simulacrum-core/src/patch.rs` | `PatchSpec` JSON schema — declarative micro-synth specification (`VoiceMode`, `WavetableSpec`, `VirtualAnalogSpec`, `FmGroupSpec`, `TransientNoiseSpec`, `FilterSpec`, `AdsrSpec`, `LfoSpec`, `MasterFxSpec`). |
| `crates/simulacrum-core/src/dsp.rs` | `#![forbid(unsafe_code)]`, allocation-free DSP kernels: Nyquist-safe 9-level `MipWavetableBank`, `poly_blep`, `CurvedAdsr`, 2x-oversampled ZDF `VoiceFilter` (`ZdfSvf2Pole`, `ZdfLadder4Pole`, `AcidDiodeLadder`), `Biquad`, and stereo `MasterBus` (Overdrive, BodyEQ, BBD Chorus, Ping-Pong Delay, 4-channel Householder FDN Reverb). |
| `crates/simulacrum-core/src/engine.rs` | `SimulacrumEngine`: 16-voice polyphonic voice allocator, authentic `MonoLegatoAcid` note stack (slide + `>100` velocity accent capacitor), and 8 standardized MIDI CC Macros (`CC1`, `CC71`, `CC72`, `CC73`, `CC74`, `CC91`, `CC93`, `CC94`). |
| `crates/simulacrum-abi/src/lib.rs` | Signals & Sorcery `WEB_INSTRUMENT_ABI_V1` (`0x46574901`) C ABI (`cdylib`) — identical exports to `open303-wasm-headless`, `msfa-wasm-headless`, and `obxf-wasm-headless`. Compiles to a **288 KB** `.wasm` binary. |
| `crates/simulacrum-foundry/src/oracle.rs` | `TargetOracle` trait + `WebAbiSharedLibOracle` (`.dylib`/`.so` FFI), `SimulacrumNativeOracle` (zero-FFI `rayon` worker), and `CommandPluginOracle` (external VST3/AU process bridge). |
| `crates/simulacrum-foundry/src/probe.rs` | 6-part Active Diagnostic MIDI Probe Suite: multi-octave pitch sweep (`C2..C5`), pitch-synchronous complex harmonic partial extraction (`H1..H48`), velocity/accent ramp, staccato/sustain gate ladder, overlapping legato glide test, and stereo quadrature chord polyphony test. |
| `crates/simulacrum-foundry/src/loss.rs` | Deterministic perceptual ear: 48-band Log-ERB/Gammatone filterbank envelopes + 3-scale (`256`, `1024`, `2048`) Multi-Resolution STFT + 10 ms temporal RMS correlation + stereo `Side/Mid` width error. |
| `crates/simulacrum-foundry/src/compiler.rs` | Bi-Level Compiler: Outer-loop Symbolic Architect (`architect_propose_topologies` + Round-2 `mutate_from_residual_forensics`) + Inner-loop `rayon`-parallelized `SEP-CMA-ES` & Coordinate Polish with analytical loudness calibration. |
| `patches/*.json` | The initial 9 inverse-compiled presets (2 KB – 8.5 KB each, pure MIT JSON). |

---

## 4. Prioritized Next Steps Roadmap

### Phase 1: Ear-Driven DSP Upgrades (Closing the Last Timbral Gaps)
1. **Learnable Waveshaper / Micro-Neural Nonlinearity (`03_acid_overdrive_screamer`):**
   - Our validation report showed clean/moderately driven FM & analog patches hitting `0.12–1.56 dB` MR-STFT (`1.5–5.4 dB` ERB), whereas extreme post-filter distortion (`03_acid_overdrive_screamer`, `9.03 dB` ERB) pushes past a fixed `tanh` curve.
   - **Action:** Add a 16-point monotonic/asymmetric spline waveshaper LUT (or a tiny 3-layer `8×8` SIMD `MicroMLP` shaper, ~150 floats fitted per patch) inside `VoiceFilter` / `MasterBus`.
2. **LFO, Vibrato, & Tempo-Sync Extraction:**
   - Currently `LfoSpec` defaults to static unless manually set.
   - **Action:** Add a 2.5-second sustained C4 probe (plus a `100 BPM` vs `140 BPM` render check) in `probe.rs`, run an FFT on the extracted pitch (`f0(t)`) and spectral-centroid (`centroid(t)`) trajectories between `0.2..18 Hz`, and directly populate `lfo.rate_hz`, `pitch_vibrato_cents`, `lfo_mod_octaves`, and `pwm_depth`.
3. **Differentiable Autograd Inner Solver (Optional 10× Fit Accuracy Boost for Wavetables/MLPs):**
   - `SEP-CMA-ES` in Rust fits ~18 continuous knobs in seconds with zero ML dependencies. If you add custom per-patch `MicroMLP` residuals or freeform 64-harmonic wavetable gradient refinement, mirroring `simulacrum-core` in Rust `burn`/`candle` (or a small PyTorch `PyO3` coaching step) lets AdamW optimize 2,000+ continuous weights simultaneously, followed by a 2-second Rust `CMA-ES` polish for zero sim-to-real drift.

### Phase 2: Native `Summoner` Hosting & LLM Symbolic Architect
4. **Direct `summoner-plugin-host` Integration (`SummonerOracle`):**
   - Replace the Python `pedalboard` subprocess bridge with a native Rust `SummonerOracle` linking `summoner = "0.4.1"` so macOS VST3 and AudioUnit scanning, preset enumeration, crash-isolated out-of-process probing, and batch rendering are 100% native Rust.
5. **Frontier LLM Outer-Loop Architect + Arbitrary Composable Node DAG:**
   - Upgrade `PatchSpec` from the 5 fixed `TopologyKind` templates to an open `Leyline`-style mini-DAG of voice/FX primitives (e.g., arbitrary parallel layers, 2-op audio-rate cross-FM + comb/Karplus-Strong resonator + chorus).
   - Wire Gemini / Claude API into `compiler.rs` so when Round-1 residual error exceeds `4.0 dB` ERB, the LLM reads the JSON `ProbeForensics` + band-by-band residual table and proposes graph mutations until the residual drops below threshold.

### Phase 3: Batch Patch Foundry & Signals & Sorcery Lab Integration
6. **Unattended Batch Foundry Crawler + Automated QA Gate:**
   - Add `simulacrum crawl --plugin <VST3/AU> --bank-dir <folder> --out-library <dir>`:
     - Probes & compiles hundreds of patches unattended overnight on your Mac.
     - Automatically rejects or retries any patch that fails the held-out sequence QA gate (e.g., require `timbre_cosine_sim >= 0.95`, `erb_envelope_db <= 5.5 dB`, zero clipping, and `< 15%` single-core Wasm CPU at 16 voices).
     - Auto-tags each accepted `PatchSpec` with musical descriptors + `CLAP` audio embeddings (plugging right into `sas-patch-service` so Gemini MIDI generation can pick patches semantically!).
7. **Drop into Signals & Sorcery Web Lab, Desktop Studio, & `.sasplay` (`Minstrel`):**
   - **Web Lab:** Load `simulacrum_abi.wasm` (`288 KB`) via `crates/simulacrum-abi/web/simulacrum_headless.worklet.mjs` (`WEB_INSTRUMENT_ABI_V1 = 0x46574901`)—it uses the exact same `AudioWorklet` C ABI contract as `open303-wasm` and `msfa-wasm`.
   - **Desktop Lab / `Familiar` / `Minstrel`:** Wrap `SimulacrumEngine` in a `familiar-plugin-sdk` instrument node (and embed the tiny `2–8 KB` `PatchSpec` JSONs directly inside `.sasplay` interactive music bundles so songs play back identically everywhere with zero external VST dependencies!).
