![Simulacrum by Signals & Sorcery](docs/images/simulacrum.png)

# Simulacrum

> *"Instead of starting with the synth to create patches, start with the patch to create the synth."*

[![License: MIT](https://img.shields.io/badge/License-MIT-6AF2C5.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-Safe%20Zero--Alloc%20DSP-0C1016.svg)](crates/simulacrum-core)
[![WebAssembly](https://img.shields.io/badge/Wasm-WEB__INSTRUMENT__ABI__V1-A78BFA.svg)](crates/simulacrum-abi)

**Simulacrum** is an open-source **inverse synthesizer compiler** and **zero-allocation pure-Rust / WebAssembly synth engine** crafted by **[Signals & Sorcery](https://github.com/signalsandsorcery)**.

Modern music production is trapped behind heavy, platform-locked desktop plugins: a single project might depend on gigabytes of native VST3/AU binaries that cannot run in a mobile browser, an interactive game or web player, a headless agent workflow, or an open portable music format like **Runepact (`.sasplay`)**.

Simulacrum flips synthesizer design upside down:
1. **Treat any synthesizer patch as an acoustic black box.** Simulacrum's **Foundry** sends a diagnostic MIDI probe suite into any hosted instrument (`.vst3`, `.component`, or headless C++ `.dylib`/`.so`)—sweeping octaves, velocities, staccato/sustain gates, overlapping legato slides, polyphonic chords, and host tempos (`100` vs `140 BPM`).
2. **Listen with a deterministic perceptual ear.** A 48-band Log-ERB / Gammatone auditory filterbank + 3-scale Multi-Resolution STFT analyzer extracts harmonic wavetable trajectories (`[Early, Mid, Sustain]`), filter & loudness contours, RC glide circuits, LFO modulation, and nonlinear saturation.
3. **Distill a featherweight micro-synth twin (`PatchSpec`).** A bi-level symbolic + `SEP-CMA-ES` evolutionary solver synthesizes a self-contained **3–10 KB JSON `PatchSpec`** (zero copyrighted samples, zero proprietary ROMs, zero ML runtime weights).
4. **Play anywhere at native speed.** The `#![forbid(unsafe_code)]`, allocation-free **`simulacrum-core`** engine and **~340 KB `simulacrum_abi.wasm`** module render every compiled patch on macOS, Linux, Windows, iOS/Android browsers (`AudioWorklet`), and embedded Rust hosts.

Out of the box, this repository ships **both**:
- **The complete self-training Foundry & utilities** (`simulacrum` CLI, native VST3 render daemon, Python `pedalboard` AU/VST3 bridge, open-source C++ synth oracle builder, library merger & deduplicator, and library sanitizer).
- **A ready-to-play 3,369-patch library (`library/`)** covering all **24** Signals & Sorcery instrument categories (`Synths`, `Basses`, `Plucks`, `Pads`, `Keys`, `Brass`, `FX`, `Rhythms`, `Organs`, `Strings`, `Winds`, `Vocals`, and more; `Kicks`, `Snares`, `Hats` and `808s` have only a few), verified on held-out musical MIDI phrases at **`1.68 dB` mean MR-STFT error** and **`0.960` mean timbre cosine similarity**.

---

## How the Transmutation Works

![The Foundry probes a synth with MIDI, analyzes 48 ERB bands, fits a model, checks it against unseen phrases, and exports PatchSpec JSON.](docs/images/foundry.png)

<details>
<summary>View the detailed compilation steps as text</summary>

```text
┌──────────────────────────────┐
│  Any Target Synth + Preset   │  VST3 · AudioUnit · Headless C++ (.dylib / .so)
└──────────────┬───────────────┘
               │  1. Active MIDI Probe Suite (C2..C5, vel 50..122, legato slides, tempo sync)
               ▼
┌──────────────────────────────┐
│   Acoustic Forensics & Ear   │  Harmonic partials H1..H48 · 48-band Log-ERB · 3-scale MR-STFT
└──────────────┬───────────────┘
               │  2. Bi-Level Inverse Foundry (Topology Architect + Parallel SEP-CMA-ES + 17-knot Waveshaper)
               ▼
┌──────────────────────────────┐
│   Held-Out Musical QA Gate   │  Evaluated on unseen acid basslines, Cm9..G7b9 chords & EP phrases
└──────────────┬───────────────┘
               │  3. Emits portable JSON + Two-Tier SHA-256 / Acoustic Dedup Ledger
               ▼
┌──────────────────────────────┐
│   PatchSpec JSON (3–10 KB)   │ ──► simulacrum-core (Rust)  &  simulacrum_abi.wasm (340 KB WebAudio)
└──────────────────────────────┘
```

</details>

---

## Real-Time Engine Throughput

Measured 16-voice polyphonic rendering in **`simulacrum-core`** (`#![forbid(unsafe_code)]`, zero heap allocations per callback, 48 kHz stereo, 128-frame blocks, Apple M4, macOS, `rustc 1.100.1`, `opt-level = 3`, `lto = "thin"`):

| Workload (16 active voices) | Median | Real-time factor @ 48 kHz | Single-core budget |
|---|---:|---:|---:|
| Virtual analog (`unison=1`, 16 oscs + 16 ZDF SVF) | **431.1 ns/frame** | `48.3× RT` | **2.07%** of one core |
| Virtual analog (`unison=4`, 64 oscs + 32 ZDF SVF) | **704.1 ns/frame** | `29.6× RT` | **3.38%** of one core |
| Acid 4-pole ladder (`ZdfLadder4Pole` + waveshaper) | **753.7 ns/frame** | `27.6× RT` | **3.62%** of one core |
| 4-op FM + wavetable (`unison=4`, 4-pole ladder) | **1,109.3 ns/frame** | `18.8× RT` | **5.32%** of one core |

Desktop Rust and WebAssembly builds match within **`< 0.05 dB` MR-STFT** across all four topologies (`wavetable`, `virtual_analog`, `fm`, `mono_legato_acid`). `std` builds use native floating-point intrinsics (measured above); `no_std` builds use branchless IEEE-754 `f32` polynomials.

## Step 0: Prerequisites & 60-Second Setup

You only need the standard **Rust toolchain** (`1.87+`) to play patches, embed the engine, compile WebAssembly, or run the Foundry.

- **macOS:** `xcode-select --install` + [rustup.rs](https://rustup.rs)
- **Linux (Ubuntu/Debian):** `sudo apt-get install build-essential clang pkg-config git` + [rustup.rs](https://rustup.rs)
- **Optional:**
  - `Node.js 20+` — to run the headless WebAssembly smoke test (`scripts/smoke-test-wasm.mjs`)
  - [`uv`](https://docs.astral.sh/uv/) / `Python 3.10+` — only if using the optional `pedalboard` AudioUnit/VST3 fallback script (`scripts/pedalboard_vst_oracle.py`)

Clone and build the entire workspace + WebAssembly target:

```bash
git clone https://github.com/signalsandsorcery/simulacrum-synth.git
cd simulacrum-synth

# Add the WebAssembly target once
rustup target add wasm32-unknown-unknown

# Run the unit + ABI roundtrip + deduplication test suite
cargo test --workspace

# Build the release CLI (`target/release/simulacrum`) and 340 KB Wasm synth (`simulacrum_abi.wasm`)
cargo build --release --workspace
cargo build --release --target wasm32-unknown-unknown -p simulacrum-abi
```

---

## Step 1: Hear Simulacrum Immediately

Before training anything, render one of the included compiled patches straight to a `.wav` file and play it on your speakers:

```bash
# Render one of the 9 benchmark patches (6-op FM "Crystal Tines" Electric Piano)
./target/release/simulacrum render \
  --patch patches/04_fm_crystal_tines_ep.json \
  --phrase keys \
  --out target/audition_ep.wav

# Render any patch from the 3,369-preset library (`--phrase auto` picks bass, chords, or keys automatically)
./target/release/simulacrum render \
  --patch library/patches/sim_000f3c875e9131fd.json \
  --phrase auto \
  --out target/audition_library.wav

# Listen immediately (macOS: afplay | Linux: aplay)
afplay target/audition_ep.wav
afplay target/audition_library.wav
```

Verify that the WebAssembly module renders every benchmark patch cleanly in Node.js:

```bash
node scripts/smoke-test-wasm.mjs
```

---

## Step 2: Train Your Own Patches From Scratch

Simulacrum gives you **three turnkey ways** to train new `PatchSpec` instruments on your own machine—whether you want to distill open-source C++ synths with zero commercial software installed, clone a single favorite patch from a desktop `.vst3` / `.component`, or batch-transmute an entire multi-thousand-preset library overnight.

### Path A: Train Against Open-Source C++ Reference Synths (Zero Plugins Required)

`scripts/build-oracles.sh` clones and compiles three classic open-source C++ synthesizer engines (**Open303** diode-ladder acid bass, **MSFA** 6-operator FM, and **OB-Xf** polyphonic virtual analog) into `target/oracles/` (strictly outside the MIT crate tree) so you can watch blind inverse compilation end-to-end and A/B test the held-out audio yourself:

```bash
# 1. Build libopen303_oracle, libmsfa_oracle, and libobxf_oracle into target/oracles/
./scripts/build-oracles.sh

# 2. Run the 9-patch cross-architecture blind benchmark
./target/release/simulacrum benchmark

# 3. Listen to paired held-out musical performances (sequences the optimizer NEVER saw during training!):
afplay target/validation/audio/02_acid_hollow_square_target.wav
afplay target/validation/audio/02_acid_hollow_square_simulacrum.wav

afplay target/validation/audio/04_fm_crystal_tines_ep_target.wav
afplay target/validation/audio/04_fm_crystal_tines_ep_simulacrum.wav
```

You can also train a single patch from any `WEB_INSTRUMENT_ABI_V1` `.dylib`/`.so` oracle directly:

```bash
./target/release/simulacrum compile \
  --name "My Custom Acid Saw" \
  --synth "Open303" \
  --category "Bass" \
  --oracle-lib target/oracles/libopen303_oracle.dylib \
  --preset target/oracles/presets/open303/acid_saw.json \
  --out-patch target/my_acid_saw.json \
  --out-renders target/my_acid_ab
```

---

### Path B: Train From Any Installed Desktop VST3 (Fast Native Daemon)

On macOS, Simulacrum includes a persistent, crash-isolated native Objective-C++ VST3 hosting daemon (`scripts/vst3_oracle_daemon.cpp`) that renders presets faster than realtime and automatically unwraps `.fxp`, `.h2p`, `.vital`, `.nksf`, and `.vstpreset` files.

#### 1. Build the Native VST3 Daemon
If `VST3_SDK_ROOT` is not set, `./scripts/build-vst3-daemon.sh` automatically bootstraps Steinberg's official `vst3sdk` into `target/vst3sdk` and compiles `target/oracles/simulacrum-vst3-daemon`:

```bash
./scripts/build-vst3-daemon.sh
```

#### 2. Train a Single VST3 Patch (`simulacrum compile --vst3`)
Point `--vst3` at any `.vst3` instrument in `/Library/Audio/Plug-Ins/VST3/` and `--preset` at any patch file, plus `--out-renders` to save paired `[target_held_out.wav, simulacrum_held_out.wav]` audio for blind A/B listening:

```bash
./target/release/simulacrum compile \
  --name "Velvet Poly Brass" \
  --synth "Surge XT" \
  --category "Brass" \
  --vst3 "/Library/Audio/Plug-Ins/VST3/Surge XT.vst3" \
  --preset "/Library/Application Support/Surge XT/patches_factory/Polysynths/Poly Brass.fxp" \
  --out-patch target/velvet_poly_brass.json \
  --out-renders target/velvet_poly_brass_ab

# Audition original VST3 vs. distilled Simulacrum patch on the held-out chord sequence:
afplay target/velvet_poly_brass_ab/target_held_out.wav
afplay target/velvet_poly_brass_ab/simulacrum_held_out.wav
```

#### 3. Batch-Crawl an Entire Preset Folder (`simulacrum crawl`)
Crawl thousands of presets unattended. Every candidate patch is:
- **Pre-deduplicated before probing** by `source_sha256` (raw preset bytes — re-running `crawl` after adding new presets to a bank skips already-imported patches in `< 1 ms`).
- **Post-deduplicated after probing** by `afp1` (quantized acoustic fingerprint — catches identical sounds copied under different filenames).
- **Categorized automatically** into Signals & Sorcery's 24 official preset categories using both preset metadata and measured fundamental pitch / harmonicity / decay forensics.
- **Gated on held-out musical phrases** (`--max-erb-db 8.5`, `--min-cosine-sim 0.90`) so poor fits never pollute your library.

```bash
./target/release/simulacrum crawl \
  --synth "MySynth" \
  --vst3 "/Library/Audio/Plug-Ins/VST3/MySynth.vst3" \
  --bank-dir "/path/to/MySynth/Presets" \
  --extensions "fxp,vstpreset,vital,h2p,nksf" \
  --out-library target/my_custom_library \
  --showcase-ab-dir target/my_custom_library_ab \
  --showcase-max 10
```

#### 4. Parallel Multi-Worker Sharding & Merging (For 1,000+ Preset Banks)
To saturate all CPU cores across a huge preset collection, shard a crawl across `N` workers (`--shard-index 0..N-1 --shard-count N`) and deterministically merge them with `merge-libraries`:

```bash
# Run 4 parallel shard crawls
for i in 0 1 2 3; do
  ./target/release/simulacrum crawl \
    --synth "MySynth" \
    --vst3 "/Library/Audio/Plug-Ins/VST3/MySynth.vst3" \
    --bank-dir "/path/to/MySynth/Presets" \
    --shard-index "$i" \
    --shard-count 4 \
    --out-library "target/stage_shard_${i}" &
done
wait

# Merge all shards with full SHA-256 + acoustic deduplication and name collision disambiguation
./target/release/simulacrum merge-libraries \
  --inputs target/stage_shard_0,target/stage_shard_1,target/stage_shard_2,target/stage_shard_3 \
  --out-library target/my_custom_library
```

#### 5. Optional: Sanitize Display Metadata Before Publishing (`scripts/sanitize-library.py`)
If you crawl presets from third-party synths and want clean, synth-neutral patch IDs (`sim_<16-hex>.json`) and display titles while keeping `source_sha256` and `afp1` deduplication hashes intact for future incremental crawls:

```bash
python3 scripts/sanitize-library.py --library target/my_custom_library
```

---

### Path C: Train From macOS AudioUnits (`.component`) or Linux VST3 via `pedalboard`

For AudioUnit `.component` plugins on macOS or VST3 plugins on Linux, `scripts/pedalboard_vst_oracle.py` provides a zero-config [`uv`](https://docs.astral.sh/uv/) subprocess bridge powered by Spotify's `pedalboard`:

```bash
chmod +x ./scripts/pedalboard_vst_oracle.py

./target/release/simulacrum compile \
  --name "Warm Stage Keys" \
  --category "Keys" \
  --oracle-cmd ./scripts/pedalboard_vst_oracle.py \
  --preset "/Library/Audio/Plug-Ins/Components/Surge XT.component::/path/to/patch.fxp" \
  --out-patch target/warm_stage_keys.json \
  --out-renders target/warm_stage_keys_ab
```

---

## Step 3: Embed Simulacrum in Your Own Software

![The playback engine takes a PatchSpec and MIDI, synthesizes up to 16 voices, filters each voice, then mixes and processes the stereo output.](docs/images/playback-engine.png)

### Option 1: Pure Rust (`simulacrum-core`)
`simulacrum-core` has `#![forbid(unsafe_code)]`, zero runtime allocations on the audio thread, and depends only on `serde` / `serde_json` for loading `PatchSpec` JSONs. It also builds without the standard library (`default-features = false`), and it takes MPE (`set_mpe_mode`) and your own tuning (`set_tuning_table`).

The crates are not on crates.io yet, so take them from this repository:

```toml
[dependencies]
simulacrum-core = { git = "https://github.com/signalsandsorcery/simulacrum-synth", rev = "<a commit>" }
```

```rust
use simulacrum_core::SimulacrumEngine;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let sample_rate = 48_000.0;
    let mut engine = SimulacrumEngine::new(sample_rate);

    // Load any compiled 3-10 KB PatchSpec JSON directly from bytes
    let json_bytes = std::fs::read("patches/04_fm_crystal_tines_ep.json")?;
    engine.load_patch_bytes(&json_bytes)?;

    // Trigger MIDI Note On (C4 = 60, velocity = 100) + Mod Wheel (CC1 = 48)
    engine.midi_event(0x90, 60, 100);
    engine.midi_event(0xB0, 1, 48);

    // Render 32-sample realtime stereo blocks (zero heap allocations)
    let mut left = [0.0f32; 32];
    let mut right = [0.0f32; 32];
    engine.process_block(&mut left, &mut right);

    // MIDI Note Off
    engine.midi_event(0x80, 60, 0);
    Ok(())
}
```

### Option 2: Browser WebAssembly `AudioWorklet` (`simulacrum-abi`)
`simulacrum-abi` compiles to a standalone **~340 KB** `wasm32-unknown-unknown` module implementing Signals & Sorcery's `WEB_INSTRUMENT_ABI_V1` (`0x46574901`). Drop [`crates/simulacrum-abi/web/simulacrum_standalone.worklet.mjs`](crates/simulacrum-abi/web/simulacrum_standalone.worklet.mjs) + `simulacrum_abi.wasm` into any web app:

```js
// 1. Register the standalone AudioWorklet processor
await audioContext.audioWorklet.addModule('/simulacrum_standalone.worklet.mjs');
const wasmBytes = await fetch('/simulacrum_abi.wasm').then((r) => r.arrayBuffer());
const patchBytes = new TextEncoder().encode(
  await fetch('/patches/sim_000f3c875e9131fd.json').then((r) => r.text())
);

// 2. Create the synth node and wait for Wasm initialization
const synthNode = new AudioWorkletNode(audioContext, 'simulacrum-standalone-synth', {
  numberOfInputs: 0,
  numberOfOutputs: 1,
  outputChannelCount: [2],
  processorOptions: { wasmBytes },
});
synthNode.connect(audioContext.destination);

synthNode.port.onmessage = ({ data }) => {
  if (data?.type === 'ready') {
    // 3. Load any PatchSpec JSON and play MIDI Note On / Note Off events
    synthNode.port.postMessage({ type: 'preset', bytes: patchBytes });
    synthNode.port.postMessage({ type: 'midi', status: 0x90, data1: 48, data2: 110 }); // C3 Note On
    setTimeout(() => {
      synthNode.port.postMessage({ type: 'midi', status: 0x80, data1: 48, data2: 0 }); // C3 Note Off
    }, 600);
  }
};
```

---

## CLI Reference (`simulacrum --help`)

| Subcommand | Purpose |
| :--- | :--- |
| `simulacrum render` | Render any `PatchSpec` JSON (`--patch`) to a 48 kHz stereo `.wav` (`--out`) using an automatic or chosen musical phrase (`--phrase auto\|bass\|chords\|keys`). |
| `simulacrum compile` | Probe a single external synth patch (`--vst3`, `--oracle-lib`, or `--oracle-cmd`) and inverse-compile a `PatchSpec` JSON (`--out-patch`), with optional held-out A/B WAV output (`--out-renders`). |
| `simulacrum crawl` | Recursively distill an entire preset bank (`--bank-dir`) into a deduplicated, QA-gated Simulacrum library (`--out-library`) with one `preset-manifest.json`. |
| `simulacrum merge-libraries` | Deterministically merge multiple parallel shard crawls (`--inputs a,b,c`) into one unified library (`--out-library`) with full two-tier deduplication. |
| `simulacrum benchmark` | Run the reproducible 9-patch cross-architecture blind benchmark across Open303, MSFA DX7, and OB-Xf and emit `target/validation/VALIDATION_REPORT.md` + paired A/B WAVs. |

---

## Repository Map

| Path | Description |
| :--- | :--- |
| [`crates/simulacrum-core`](crates/simulacrum-core) | `#![forbid(unsafe_code)]`, realtime-safe synth engine: mip-mapped 2D harmonic wavetables (`[Early, Mid, Sustain]`), dual PolyBLEP VA oscillators, 4-operator FM with feedback, 2x-oversampled ZDF SVF / 4-pole Ladder / Acid-Diode filters, 17-knot `NonlinearWaveshaper`, mono-legato RC glide + accent circuits, 3-band `BodyEq`, stereo BBD `Chorus`, `Delay`, 4-channel Householder FDN `Reverb`, 8 MIDI CC Macros, and 24/44 S&S taxonomy + FIPS 180-4 `SHA-256`. |
| [`crates/simulacrum-abi`](crates/simulacrum-abi) | `WEB_INSTRUMENT_ABI_V1` (`0x46574901`) C FFI & `wasm32-unknown-unknown` target + [`simulacrum_headless.worklet.mjs`](crates/simulacrum-abi/web/simulacrum_headless.worklet.mjs). |
| [`crates/simulacrum-foundry`](crates/simulacrum-foundry) | Active MIDI Probe Suite, Log-ERB & Multi-Resolution STFT perceptual analyzer, Bi-Level Symbolic + `SEP-CMA-ES` inverse compiler, native VST3 daemon pool, and two-tier deduplicating batch crawler. |
| [`library/`](library) | **3,369** QA-verified Simulacrum `PatchSpec` JSON presets + their index by category (`preset-manifest.json`). |
| [`patches/`](patches) | **9** reference benchmark `PatchSpec` JSONs from the cross-architecture validation suite ([`VALIDATION_REPORT.md`](VALIDATION_REPORT.md)). |
| [`scripts/`](scripts) | Turnkey build & training utilities: `build-oracles.sh`, `build-vst3-daemon.sh`, `vst3_oracle_daemon.cpp`, `pedalboard_vst_oracle.py`, `sanitize-library.py`, and `smoke-test-wasm.mjs`. |

---

## License

Released under the **[MIT License](LICENSE)** by **[Signals & Sorcery](https://github.com/signalsandsorcery)** — making interactive music easier to create, share, play, and build software for.
