# Simulacrum Synth — Architecture & Validation Plan

> **Core Thesis:** *"Instead of starting with the synth to create patches, start with the patch to create the synth."*

Simulacrum separates **offline inverse synth compilation** (`simulacrum-foundry`) from a **lean, deterministic, zero-allocation runtime instrument** (`simulacrum-core` + `simulacrum-abi`) designed for **Signals & Sorcery Lab**, **Web Lab** (`WEB_INSTRUMENT_ABI_V1` WebAssembly `AudioWorklet`), and `.sasplay` (`Minstrel`).

---

## 1. System Architecture

```mermaid
flowchart LR
    subgraph Foundry["Offline Patch Foundry (Mac / Linux / Cloud)"]
        Oracle["Target Synth Oracle\n(Summoner VST3/AU on Mac,\nor Headless C++ .so/.dylib)"]
        Probes["Active MIDI Probe Suite\n(Pitch sweep, Velocity/Accent,\nGate ladder, Legato, Chord)"]
        Forensics["Acoustic Forensics &\nDirect Spectral Extraction\n(Wavetables, ADSR, Formants)"]
        Architect["Outer Loop: Symbolic Architect\n(Selects & Mutates Minimal\nPatchSpec DSP Topology)"]
        Solver["Inner Loop: Parallel Rust Solver\n(CMA-ES + Powell over 15-25\nSmooth Continuous Params)"]
        QA["Held-Out Musical Sequence\nA/B Perceptual Verifier"]

        Oracle --> Probes --> Forensics --> Architect
        Architect <-->|"Residual & Bound Forensics"| Solver
        Solver --> QA
    end

    subgraph Runtime["Runtime Instrument (MIT, Pure Rust, Zero-Alloc Audio Path)"]
        Patch["Compiled PatchSpec (.json)\n(5-25 KB: Topology + Params +\nExtracted Harmonic Tables + Macros)"]
        Core["simulacrum-core\n(Composable Voice ISA + ZDF Filters\n+ Spline Envelopes + Stereo FX)"]
        Wasm["simulacrum-abi\n(WEB_INSTRUMENT_ABI_V1 = 0x46574901\nNative .so/.dylib + WebAssembly)"]
    end

    QA -->|"Accepted Preset"| Patch --> Core --> Wasm
```

---

## 2. Why Headless Hosting Works Without Audio Hardware (VM & Mac)

Audio instrument plugins and headless synth engines are pure functions of `(PresetState, SampleRate, TimedMidiEvents) -> StereoPcmBuffers`. They do **not** require physical speakers, CoreAudio/ALSA hardware, or a GUI window to render patches:

1. **Linux & macOS Headless C++ Oracles (`WEB_INSTRUMENT_ABI_V1`):**
   - `msfa-wasm-headless` (6-Operator Yamaha DX7 FM engine — Apache-2.0)
   - `open303-wasm-headless` (Roland TB-303 Diode-Ladder Acid engine — MIT)
   - `obxf-wasm-headless` (Oberheim OB-Xf Polyphonic Virtual-Analog engine — GPL-3.0, loaded strictly out-of-repo as an external black-box shared library oracle)
2. **macOS Commercial VST3 / AudioUnit Oracles:**
   - `TargetOracle` abstracts patch rendering behind a small Rust trait so `summoner-plugin-host` (or a thin `pedalboard` bridge) drops right in on macOS to probe commercial `.vst3` and `.component` instruments at >200× real-time offline speed.

---

## 3. Workspace Layout

| Crate / Path | License | Responsibility |
| :--- | :--- | :--- |
| `crates/simulacrum-core` | MIT | `#![forbid(unsafe_code)]`, realtime-safe composable synth engine (`PatchSpec`, `WavetableOsc`, `VaOsc`, `FmGroup`, `TransientExciter`, ZDF `Svf`/`Ladder`/`Diode` filters, curved envelopes, legato/accent circuit, `Overdrive`, `Chorus`, `Delay`, `Reverb`, `BodyEq`, 8 standardized Macros). |
| `crates/simulacrum-abi` | MIT | Exports Signals & Sorcery `WEB_INSTRUMENT_ABI_V1` (`0x46574901`) for both `wasm32-unknown-unknown` (`AudioWorklet`) and native `.so`/`.dylib` FFI testing. |
| `crates/simulacrum-foundry` | MIT | `TargetOracle` FFI loader, 6-part Diagnostic MIDI Probe Suite, deterministic perceptual audio loss (Log-ERB/CQT Filterbank + Multi-Resolution STFT + Envelope + Stereo Mid/Side), direct harmonic wavetable & ADSR extractor, Bi-Level Symbolic Architect + `rayon`-parallelized `CMA-ES` continuous optimizer, and held-out musical sequence validator. |
| `scripts/build-oracles.sh` | MIT | Cross-platform (Linux `.so` / macOS `.dylib`) script that clones and compiles external ground-truth C++ synths (`MSFA`, `Open303`, `OB-Xf`) into `target/oracles/` for black-box benchmarking. |
| `patches/` | MIT | Compiled `PatchSpec` presets generated and verified by the foundry. |

---

## 4. Validation Protocol ("No Cheating on Single Notes")

A compiled `PatchSpec` is **never** evaluated solely on the single note it was probed on:
1. **Training Probes:** Multi-octave single notes (`C2..C6`), velocity ramp (`45, 85, 118`), short vs. long gate, overlapping legato pair (`C2 -> C3`), and 2-note interval (`C3 + G3`).
2. **Held-Out Validation Sequences:** Real multi-bar musical MIDI performances (303 acid pattern with slides & accents, polyphonic chord progression across registers, expressive FM electric piano / bell melody, and multi-octave arpeggio) rendered identically through both the C++ ground-truth synth and `simulacrum-abi`, scored on held-out perceptual distance (dB Multi-Scale Spectral + ERB Envelope correlation + RMS dynamics).
