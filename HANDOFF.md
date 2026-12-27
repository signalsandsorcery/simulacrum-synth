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

## 2. Cloning Commercial macOS VST3 Patches Natively (`simulacrum-vst3-daemon`)

Any installed macOS `.vst3` (`/Library/Audio/Plug-Ins/VST3/`) can be hosted directly out-of-process at faster-than-realtime speed via the native Objective-C++ `simulacrum-vst3-daemon` (compiled against the Steinberg VST3 SDK, with automatic vendor preset unwrapping for Serum/Surge XT `.fxp`, u-he Diva `.h2p`, Vital `.vital`, Native Instruments `.nksf`, and Steinberg `.vstpreset`, plus crash isolation and periodic 200-preset daemon recycling):

```bash
./scripts/build-vst3-daemon.sh

./target/release/simulacrum crawl \
  --synth "Diva" \
  --vst3 "/Library/Audio/Plug-Ins/VST3/Diva.vst3" \
  --bank-dir "/Library/Audio/Presets/u-he/Diva" \
  --extensions h2p \
  --out-library library \
  --showcase-ab-dir target/validation/audio/installed_synths_ab
```

### Unified Signals & Sorcery Multi-Synth Library (`library/`)
`library/` now contains **3,369 QA-verified, two-tier deduplicated Simulacrum presets** (28 MB total JSON, `3,369 / 3,369` verified through `simulacrum_abi.wasm`):
- **u-he Diva** (Factory + Atmos/Deform/Oxide/Performer): **1,575** presets
- **Surge XT** (S&S Curated `~/Documents/Surge XT` + Factory): **673** presets
- **OB-Xf** (Oberheim Polyphonic Virtual Analog): **480** presets
- **Vital**: **297** presets
- **Xfer Serum**: **278** presets
- **MSFA DX7** (6-Operator FM): **39** presets
- **Open303** (TB-303 Diode-Ladder Acid): **27** presets
- *(Note on Native Instruments Massive X: `.nksf` RIFF `PCHK` unwrapping is built into `vst3_daemon.rs`; run `simulacrum crawl --synth "Massive X" --vst3 "/Library/Audio/Plug-Ins/VST3/Massive X.vst3" --bank-dir "/Users/Shared/Massive X Factory Library" --out-library library` whenever Native Access / `NTKDaemon` is active on the host Mac.)*
- **Coverage & Fidelity:** Populates **24/24** official S&S categories and **44/44** Desktop `-Low`/`-Hi` register buckets at **`1.68 dB`** mean held-out Multi-Resolution STFT error, **`5.61 dB`** mean Log-ERB error, and **`0.960`** mean timbre cosine similarity.

### Optional Python `pedalboard` Fallback Bridge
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

---

## 3. Codebase Map (Where Everything Lives)

| File | What It Does |
| :--- | :--- |
| `crates/simulacrum-core/src/patch.rs` | `PatchSpec` JSON schema — declarative micro-synth specification (`VoiceMode`, `WavetableSpec`, `VirtualAnalogSpec`, `FmGroupSpec`, `TransientNoiseSpec`, `FilterSpec`, `AdsrSpec`, `LfoSpec` with tempo-sync metadata, 17-knot `WaveshaperSpec`, `MasterFxSpec`, and `PatchProvenance`). |
| `crates/simulacrum-core/src/taxonomy.rs` | Signals & Sorcery 24 `OFFICIAL_PRESET_CATEGORIES` (`SandsPresetCategory`), 44 `-Low`/`-Hi` Desktop bucket builder, canonical `InstrumentType` track roles, Serum/u-he/factory prefix & noun mapper, and pure-Rust FIPS 180-4 `SHA-256` (`source_sha256`). |
| `crates/simulacrum-core/src/dsp.rs` | `#![forbid(unsafe_code)]`, allocation-free DSP kernels: Nyquist-safe 9-level `MipWavetableBank`, `poly_blep`, `CurvedAdsr`, 2x-oversampled ZDF `VoiceFilter` (`ZdfSvf2Pole`, `ZdfLadder4Pole`, `AcidDiodeLadder` with 135 Hz feedback HPF), 2x-oversampled 17-knot `NonlinearWaveshaper`, `Biquad`, and stereo `MasterBus`. |
| `crates/simulacrum-core/src/engine.rs` | `SimulacrumEngine`: 16-voice polyphonic voice allocator, authentic `MonoLegatoAcid` note stack (slide + `>100` velocity accent capacitor), per-voice or post-VCA waveshaping, and 8 standardized MIDI CC Macros (`CC1`, `CC71`, `CC72`, `CC73`, `CC74`, `CC91`, `CC93`, `CC94`). |
| `crates/simulacrum-abi/src/lib.rs` | Signals & Sorcery `WEB_INSTRUMENT_ABI_V1` (`0x46574901`) C ABI (`cdylib`) — identical exports to `open303-wasm-headless`, `msfa-wasm-headless`, and `obxf-wasm-headless`. Compiles to a **~319 KB** `.wasm` binary. |
| `crates/simulacrum-foundry/src/oracle.rs` | `TargetOracle` trait (with `render_with_bpm` host tempo probing) + `WebAbiSharedLibOracle` (`.dylib`/`.so` FFI), `SimulacrumNativeOracle`, and `CommandPluginOracle` (external VST3/AU process bridge). |
| `crates/simulacrum-foundry/src/probe.rs` | Active Diagnostic MIDI Probe Suite: multi-octave pitch sweep (`C2..C5`), pitch-synchronous harmonic partial extraction (`H1..H48`), velocity/accent ramp, staccato/sustain gate ladder, subharmonic-vetoed legato RC glide tracker, tritone polyphony detector, and 2.4s sustained C4 LFO/vibrato/tremolo/PWM + `100 vs 140 BPM` tempo-sync extractor. |
| `crates/simulacrum-foundry/src/catalog.rs` | Hybrid metadata + acoustic forensics S&S category & `-Low`/`-Hi` register classifier, Tier-1 `source_sha256` + Tier-2 `afp1` acoustic fingerprint deduplication ledger, same-name collision disambiguator, held-out musical sequence QA gate, and `simulacrum crawl` dual manifest emitter. |
| `crates/simulacrum-foundry/src/loss.rs` | Deterministic perceptual ear: 48-band Log-ERB/Gammatone filterbank envelopes + 3-scale (`256`, `1024`, `2048`) Multi-Resolution STFT + 10 ms temporal RMS correlation + stereo `Side/Mid` width error. |
| `crates/simulacrum-foundry/src/compiler.rs` | Bi-Level Compiler: Outer-loop Symbolic Architect + `SEP-CMA-ES` & Coordinate Polish + post-polish 17-knot `NonlinearWaveshaper` transfer-curve fitter. |
| `patches/*.json` | The 9 inverse-compiled benchmark presets (~2.8 KB – 9.5 KB each, pure MIT JSON with S&S `PatchProvenance`). |

---

## 4. Remaining Next Steps Roadmap

### Phase 1: Optional Differentiable Autograd Inner Solver
1. **Differentiable Autograd Inner Solver (Optional Fit Boost for Freeform Wavetables/MicroMLPs):**
   - `SEP-CMA-ES` + 17-knot `NonlinearWaveshaper` spline polish in Rust fits active topologies to `1.58 dB` average MR-STFT (`4.22 dB` ERB, `0.992` timbre cosine similarity) with zero ML runtime dependencies. Mirroring `simulacrum-core` in `burn`/`candle` (or PyTorch `PyO3`) would allow simultaneous gradient refinement of 2,000+ freeform wavetable partial weights before final Rust `CMA-ES` polish.

### Phase 2: Native `Summoner` Hosting & LLM Symbolic Architect
2. **Direct `summoner-plugin-host` Integration (`SummonerOracle`):**
   - Replace the Python `pedalboard` subprocess bridge with a native Rust `SummonerOracle` linking `summoner` so macOS VST3 and AudioUnit scanning, preset enumeration, crash-isolated out-of-process probing, and batch rendering are 100% native Rust.
3. **Frontier LLM Outer-Loop Architect + Arbitrary Composable Node DAG:**
   - Upgrade `PatchSpec` from the 5 `TopologyKind` templates to an open `Leyline`-style mini-DAG of voice/FX primitives (arbitrary parallel layers, 2-op audio-rate cross-FM + comb/Karplus-Strong resonator + chorus), invoking Gemini/Claude when Round-1 residual exceeds `4.0 dB` ERB.

### Phase 3: Signals & Sorcery Lab & `.sasplay` Runtime Wiring
4. **CLAP Semantic Embeddings & Lab / `.sasplay` (`Minstrel`) Host Integration:**
   - Optionally index compiled libraries with `LAION-CLAP` embeddings alongside the 24/44 S&S category manifests.
   - Load `simulacrum_abi.wasm` (`WEB_INSTRUMENT_ABI_V1 = 0x46574901`) + `preset-manifest.json` in **Web Lab**, wrap `SimulacrumEngine` + `desktop-category-manifest.json` in **Desktop Studio / `Familiar`**, and embed compiled `PatchSpec` JSONs inside `.sasplay` bundles for zero-dependency playback in **Minstrel**.
