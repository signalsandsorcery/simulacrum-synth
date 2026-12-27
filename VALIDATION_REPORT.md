# Simulacrum Cross-Synth Validation Report

Evaluated strictly on **held-out multi-bar musical MIDI sequences** (never seen during active probing or parameter optimization) rendered through the Signals & Sorcery `WEB_INSTRUMENT_ABI_V1` (`0x46574901`) binary interface at `48 kHz` on Apple Silicon macOS.

## 1. Benchmark Setup

* **Three Distinct C++ Ground-Truth Synthesizer Engines (Probed Blindly via `WEB_INSTRUMENT_ABI_V1`):**
  1. **`Open303`** — Roland TB-303 analog-modeled diode-ladder monophonic acid synthesizer (4× oversampled `TeeBeeFilter`, RC legato pitch slide, `>100` velocity accent sweep circuit, high-gain asymmetric overdrive).
  2. **`MSFA`** — Yamaha DX7 6-operator digital phase-modulation (FM) synthesizer (per-operator multi-stage envelopes, velocity-to-index sensitivity, operator feedback).
  3. **`OB-Xf`** — Oberheim OB-X polyphonic virtual-analog subtractive synthesizer (dual oscillators, PWM, stereo voice spread, multimode/4-pole analog filters).
* **Held-Out Musical MIDI Sequences (Zero Overlap with Probe Stimuli):**
  * `acid_303_sequence`: 16-step 130 BPM acid bassline spanning `C2..D#3` with overlapping legato slides and `>100` velocity accents.
  * `expressive_keys_phrase`: 3.5-octave expressive polyphonic phrase (`Ab2..G5`) with wide velocity shading (`52..122`).
  * `poly_chords_sequence`: 4-bar 5-voice jazz/synth chord progression (`Cm9 -> Abmaj7 -> Fm7 -> G7b9`) with human voice stagger.

---

## 2. Held-Out Sequence Results

| Patch ID | Source C++ Synth & Preset | S&S Category & Desktop Buckets | Synthesized Topology | Auto Voice Mode | Held-Out Sequence | Init Baseline MR-STFT (dB) | Simulacrum MR-STFT (dB) | Init ERB (dB) | Simulacrum ERB (dB) | Timbre Cosine Sim | Temporal Env Corr | Compiled Preset Size |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01_acid_saw_1987` | Open303 :: `phuture-1987-saw` | `Basses` (`Basses-Low, Basses-Hi`) | `mono_acid_diode_303` | `MonoLegatoAcid` | `acid_303_sequence` | 3.00 | **4.15** | 13.31 | **6.42** | **0.997** | **0.941** | 2.9 KB |
| `02_acid_hollow_square` | Open303 :: `silver-box-hollow-square` | `Basses` (`Basses-Low, Basses-Hi`) | `mono_acid_diode_303` | `MonoLegatoAcid` | `acid_303_sequence` | 3.35 | **1.49** | 12.82 | **4.98** | **0.999** | **0.941** | 2.9 KB |
| `03_acid_overdrive_screamer` | Open303 :: `rave-distortion-screamer` | `Synths` (`Synths-Low, Synths-Hi`) | `mono_acid_diode_303` + `NonlinearWaveshaper` | `MonoLegatoAcid` | `acid_303_sequence` | 7.44 | **5.46** | 12.44 | **8.25** | **0.998** | **0.929** | 3.0 KB |
| `04_fm_crystal_tines_ep` | MSFA DX7 :: `Crystal Tines.dx7` | `Keys` (`Keys-Low, Keys-Hi`) | `fm_4op_metallic_bell` + `TransientExciter` | `Polyphonic` | `expressive_keys_phrase` | 4.62 | **0.14** | 12.62 | **1.66** | **0.993** | **0.928** | 4.0 KB |
| `05_fm_tubular_chime` | MSFA DX7 :: `Tubular Chime.dx7` | `Bells` (`Bells-Low, Bells-Hi`) | `wavetable_zdf_hybrid` | `Polyphonic` | `expressive_keys_phrase` | 3.59 | **0.49** | 9.39 | **2.96** | **0.997** | **0.924** | 9.3 KB |
| `06_fm_slap_bass` | MSFA DX7 :: `Slap Snap Bass.dx7` | `Basses` (`Basses-Low`) | `analog_dual_poly_ob` + `TransientExciter` | `Polyphonic` | `expressive_keys_phrase` | 2.81 | **0.40** | 11.24 | **1.54** | **0.995** | **0.958** | 2.8 KB |
| `07_obxf_analog_brass` | OB-Xf :: `J60 Brass.fxp` | `Brass` (`Brass-Low, Brass-Hi`) | `analog_dual_poly_ob` | `Polyphonic` | `poly_chords_sequence` | 5.67 | **0.83** | 11.12 | **4.84** | **0.969** | **0.709** | 2.9 KB |
| `08_obxf_synthy_ensemble` | OB-Xf :: `Gentle Synthy Ensemble.fxp` | `Pads` (`Pads-Low, Pads-Hi`) | `wavetable_zdf_hybrid` + `BodyEq` + `NonlinearWaveshaper` | `Polyphonic` | `poly_chords_sequence` | 4.87 | **0.59** | 11.27 | **3.76** | **0.983** | **0.771** | 5.0 KB |
| `09_obxf_analog_marimba` | OB-Xf :: `013 Marimba.fxp` | `Mallets` (`Mallets-Low, Mallets-Hi`) | `wavetable_zdf_hybrid` | `Polyphonic` | `expressive_keys_phrase` | 5.47 | **0.68** | 11.97 | **3.52** | **0.993** | **0.926** | 9.5 KB |
| **AVERAGE** | *3 C++ Synth Families (9 Patches)* | *24/44 S&S Taxonomy* | *Inverse-Compiled* | *9/9 Exact* | *Unseen Musical MIDI* | 4.53 | **1.58** | 11.80 | **4.22** | **0.992** | **0.892** | **4.7 KB** |

---

## 3. Key Findings & Capabilities

1. **100% Accuracy on Articulation & Detune-Immune Polyphony Identification (9/9):**
   - Non-harmonic tritone (`C3 + F#3`) multi-harmonic comb probing cleanly separates all 3 monophonic-legato TB-303 patches from all 6 polyphonic FM and OB-Xf patches—even under wide stereo voice panning and ensemble LFO vibrato (`08_obxf_synthy_ensemble`, `width = 0.82`).
2. **High-Accuracy Perceptual Match Across Registers, Velocities & Nonlinear Distortion:**
   - Average **Multi-Resolution STFT Error** is **`1.58 dB`**, average **Log-ERB Envelope Error** is **`4.22 dB`** (a **`7.58 dB`** improvement over the loudness-matched Init baseline), and average **Timbre Cosine Similarity** reaches **`99.2%`** (`0.992`).
   - The 2×-oversampled 17-knot `NonlinearWaveshaper` and 135 Hz diode-ladder feedback highpass model heavy post-filter acid saturation (`03_acid_overdrive_screamer`: `5.46 dB` MR-STFT, `0.998` timbre cosine similarity in a `3.0 KB` preset).
3. **Signals & Sorcery 24/44 Category Mapping & Two-Tier Deduplication:**
   - Every compiled preset embeds `PatchProvenance` mapping to Studio's 24 `OFFICIAL_PRESET_CATEGORIES`, `-Low`/`-Hi` 44-bucket Desktop register splits (e.g. dark `06_fm_slap_bass` -> `["Basses-Low"]`, wide-range `01_acid_saw_1987` -> `["Basses-Low", "Basses-Hi"]`), canonical `InstrumentType` `role`, Tier-1 `source_sha256`, and Tier-2 `afp1` acoustic fingerprint.
4. **WebAssembly Readiness (`WEB_INSTRUMENT_ABI_V1` = `0x46574901`):**
   - `simulacrum-abi` compiles to a standalone **`318.9 KB` `.wasm` module** with zero external runtime dependencies and passes automated playback checks across all 9 inverse-compiled presets (`node scripts/smoke-test-wasm.mjs`).
