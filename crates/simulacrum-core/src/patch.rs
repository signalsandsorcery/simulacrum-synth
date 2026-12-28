//! Declarative `PatchSpec` schema: every preset defines its own tailored micro-synth topology.

use alloc::string::String;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

use crate::taxonomy::PatchProvenance;

/// Voice allocation and articulation behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceMode {
    /// Up to 16 polyphonic voices with click-free voice stealing.
    Polyphonic,
    /// Monophonic voice that retriggers envelopes on every note.
    MonoRetrigger,
    /// TB-303 / analog-style monophonic legato: overlapping notes glide without retriggering envelopes,
    /// and velocity > 100 engages the accent sweep circuit.
    MonoLegatoAcid,
}

/// Primary voice synthesis architecture chosen by the Symbolic Architect for a patch.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "arch", rename_all = "snake_case")]
pub enum VoiceGeneratorSpec {
    /// Bandlimited 2D morphing harmonic wavetable oscillator (1..8 spectral frames) + unison.
    Wavetable(WavetableSpec),
    /// Dual bandlimited PolyBLEP Virtual-Analog oscillators (Saw/Pulse/PWM/Sub/Unison).
    VirtualAnalog(VirtualAnalogSpec),
    /// 4-Operator Phase-Modulation (DX-style FM) cluster with feedback and per-op envelopes.
    FmOperators(FmGroupSpec),
    /// Hybrid Wavetable + Virtual Analog layer (for rich hybrid/analog-digital patches).
    HybridWtVa {
        wavetable: WavetableSpec,
        va: VirtualAnalogSpec,
        va_mix: f32,
    },
}

/// Single spectral frame represented by harmonic cosine/sine partials (1-indexed harmonics 1..=N).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HarmonicFrame {
    /// Harmonic magnitudes for harmonics 1..=N (phase-aligned for crisp pluck/saw reconstruction).
    pub magnitudes: Vec<f32>,
    /// Optional harmonic phases in radians (if empty, uses natural sawtooth/minimum-phase alignment).
    #[serde(default)]
    pub phases: Vec<f32>,
}

/// 2D bandlimited morphing wavetable generator specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WavetableSpec {
    pub frames: Vec<HarmonicFrame>,
    /// Base frame position `0.0..=1.0`.
    pub frame_pos: f32,
    /// How strongly the filter/mod envelope sweeps across wavetable frames (`-1.0..=1.0`).
    pub env_to_frame: f32,
    /// Unison voice count (`1..=5`).
    pub unison_voices: u8,
    /// Unison detune spread in cents (`0.0..=60.0`).
    pub unison_detune_cents: f32,
    /// Stereo spread of unison voices (`0.0..=1.0`).
    pub stereo_spread: f32,
    /// Whether oscillator phase resets on Note-On (`true` for plucks/basses, `false` for free-running analog pads).
    pub phase_reset: bool,
}

/// Dual PolyBLEP Virtual-Analog oscillator specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualAnalogSpec {
    /// Osc 1 continuous waveform morph (`0.0` = pure Saw, `1.0` = Pulse/Square).
    pub osc1_saw_pulse: f32,
    /// Osc 1 pulse width (`0.05..=0.95`).
    pub osc1_pulse_width: f32,
    /// LFO -> PWM depth (`0.0..=0.4`).
    pub pwm_depth: f32,
    /// Osc 2 mix (`0.0..=1.0`).
    pub osc2_level: f32,
    /// Osc 2 waveform morph (`0.0` = Saw, `1.0` = Pulse, `-1.0` = Triangle).
    pub osc2_shape: f32,
    /// Osc 2 coarse pitch offset in semitones (`-24.0..=24.0`).
    pub osc2_semitones: f32,
    /// Osc 2 fine detune in cents (`-50.0..=50.0`).
    pub osc2_detune_cents: f32,
    /// Sub-oscillator (-1 octave square/sine) level (`0.0..=1.0`).
    pub sub_level: f32,
    /// Unison voice count (`1..=4`).
    pub unison_voices: u8,
    /// Unison detune in cents (`0.0..=45.0`).
    pub unison_detune_cents: f32,
    /// Stereo pan spread across unison/dual voices (`0.0..=1.0`).
    pub stereo_spread: f32,
    /// Analog per-voice pitch drift in cents (`0.0..=12.0`).
    pub analog_drift_cents: f32,
    pub phase_reset: bool,
}

/// Single FM operator configuration.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FmOperatorSpec {
    /// Frequency ratio relative to fundamental (`0.5, 1.0, 2.0, 3.0...` or inharmonic).
    pub ratio: f32,
    /// Fine detune offset in Hz (`-15.0..=15.0`).
    pub detune_hz: f32,
    /// Output level / modulation index scale (`0.0..=12.0`).
    pub level: f32,
    /// Carrier mix sent to audio output (`0.0..=1.0`).
    pub carrier_mix: f32,
    /// Velocity sensitivity (`0.0..=1.0`).
    pub vel_sens: f32,
    /// Keyboard decay rate scaling (`0.0..=1.0`, higher notes decay faster like acoustic tines/bells).
    pub key_rate_scale: f32,
    /// Per-operator envelope.
    pub env: AdsrSpec,
}

/// 4-Operator Phase Modulation synthesis specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FmGroupSpec {
    pub ops: [FmOperatorSpec; 4],
    /// Self-feedback on Operator 0 (`0.0..=2.5` radians).
    pub feedback_op0: f32,
    /// Directed phase modulation weights: `[mod_0_to_1, mod_1_to_2, mod_2_to_3, mod_0_to_2, mod_1_to_3, mod_0_to_3]`.
    pub routing_weights: [f32; 6],
}

/// Attack / Transient & Noise exciter specification (optional parallel layer).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransientNoiseSpec {
    /// Sustained noise floor level (`0.0..=0.5`).
    pub sustain_noise_level: f32,
    /// Short attack transient burst level (`0.0..=1.0`).
    pub attack_burst_level: f32,
    /// Decay time of attack burst in milliseconds (`2.0..=120.0`).
    pub attack_burst_ms: f32,
    /// Bandpass center frequency of noise/burst (`200.0..=12000.0` Hz).
    pub bandpass_hz: f32,
    /// Pitch attack chirp in semitones (`-12.0..=24.0`, fast 8 ms pitch transient).
    pub pitch_chirp_semitones: f32,
}

impl Default for TransientNoiseSpec {
    fn default() -> Self {
        Self {
            sustain_noise_level: 0.0,
            attack_burst_level: 0.0,
            attack_burst_ms: 15.0,
            bandpass_hz: 2500.0,
            pitch_chirp_semitones: 0.0,
        }
    }
}

/// Filter topology model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FilterTopology {
    /// Bypass per-voice filter (useful for pure FM patches).
    Bypass,
    /// Zero-Delay Feedback 2-pole Cytomic State-Variable Filter with continuous LP/BP/HP morph (Oberheim OB-X style).
    ZdfSvf2Pole,
    /// Zero-Delay Feedback 4-pole saturating transistor ladder filter (Moog / Prophet / OB-4P style).
    ZdfLadder4Pole,
    /// Nonlinear 303-style diode ladder filter with bass-coupled feedback & accent sweep capacitor.
    AcidDiodeLadder,
}

/// Per-voice nonlinear filter specification.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FilterSpec {
    pub topology: FilterTopology,
    /// Base cutoff frequency in Hz (`20.0..=18000.0`).
    pub cutoff_hz: f32,
    /// Resonance (`0.0..=0.98`).
    pub resonance: f32,
    /// Continuous SVF mode morph (`0.0` = LP, `0.5` = BP/Notch, `1.0` = HP; used by `ZdfSvf2Pole`).
    pub svf_morph: f32,
    /// Internal filter saturation drive (`1.0..=6.0`).
    pub drive: f32,
    /// Pitch keytracking (`0.0` = fixed frequency, `1.0` = tracks 100% with MIDI note relative to C4).
    pub keytrack: f32,
    /// Filter envelope modulation depth in octaves (`-4.0..=7.0`).
    pub env_mod_octaves: f32,
    /// Velocity modulation of filter envelope / cutoff in octaves (`0.0..=4.0`).
    pub vel_mod_octaves: f32,
    /// 303 Accent extra filter sweep depth (`0.0..=3.5` octaves when velocity > 100).
    pub accent_sweep_octaves: f32,
    /// LFO modulation depth in octaves (`0.0..=2.5`).
    pub lfo_mod_octaves: f32,
}

/// Curved ADSR envelope specification.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct AdsrSpec {
    pub attack_ms: f32,
    pub decay_ms: f32,
    pub sustain: f32,
    pub release_ms: f32,
    /// Exponential curvature (`0.2` = snappy/exponential analog RC, `1.0` = linear).
    #[serde(default = "default_curve")]
    pub curve: f32,
}

fn default_curve() -> f32 {
    0.35
}

impl Default for AdsrSpec {
    fn default() -> Self {
        Self {
            attack_ms: 5.0,
            decay_ms: 250.0,
            sustain: 0.7,
            release_ms: 120.0,
            curve: 0.35,
        }
    }
}

/// LFO modulation specification.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LfoSpec {
    pub rate_hz: f32,
    /// `0.0` = Sine, `0.5` = Triangle, `1.0` = Smooth Sample & Hold drift.
    pub shape: f32,
    pub pitch_vibrato_cents: f32,
    pub amp_tremolo: f32,
    pub delay_onset_ms: f32,
    /// True if active tempo probing detected host-BPM synchronization.
    #[serde(default)]
    pub tempo_sync: bool,
    /// Musical note division when `tempo_sync` is true (e.g. `"1/4"`, `"1/8"`, `"1/8D"`, `"1/16"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sync_division: Option<String>,
}

impl Default for LfoSpec {
    fn default() -> Self {
        Self {
            rate_hz: 4.5,
            shape: 0.0,
            pitch_vibrato_cents: 0.0,
            amp_tremolo: 0.0,
            delay_onset_ms: 150.0,
            tempo_sync: false,
            sync_division: None,
        }
    }
}

/// Number of knots in the learnable nonlinear waveshaper LUT (`s = x / (1 + |x|) in [-1, +1]`).
pub const WAVESHAPER_POINTS: usize = 17;

fn default_waveshaper_pre_gain() -> f32 {
    1.0
}

fn default_waveshaper_pre_hpf() -> f32 {
    30.0
}

fn default_waveshaper_post_lpf() -> f32 {
    16_000.0
}

pub fn default_waveshaper_curve() -> [f32; WAVESHAPER_POINTS] {
    let mut c = [0.0f32; WAVESHAPER_POINTS];
    let mut i = 0;
    while i < WAVESHAPER_POINTS {
        c[i] = -1.0 + (i as f32) * (2.0 / (WAVESHAPER_POINTS - 1) as f32);
        i += 1;
    }
    c
}

/// Learnable 17-point nonlinear transfer-curve waveshaper (`y = LUT(x / (1 + |x|))`)
/// with pre-emphasis highpass and post-shaper tone lowpass for extreme analog/acid/tube distortion.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct WaveshaperSpec {
    /// Wet mix (`0.0` = bypassed, `1.0` = full waveshaper).
    #[serde(default)]
    pub mix: f32,
    /// Pre-shaper linear drive (`0.5..=64.0`).
    #[serde(default = "default_waveshaper_pre_gain")]
    pub pre_gain: f32,
    /// Input DC bias / asymmetry (`-0.85..=0.85`) generating even-order tube/diode harmonics.
    #[serde(default)]
    pub bias: f32,
    /// Pre-shaper bass-tightening highpass cutoff in Hz (`10.0..=350.0`).
    #[serde(default = "default_waveshaper_pre_hpf")]
    pub pre_hpf_hz: f32,
    /// Post-shaper cabinet/tone lowpass cutoff in Hz (`1000.0..=20000.0`).
    #[serde(default = "default_waveshaper_post_lpf")]
    pub post_lpf_hz: f32,
    /// Apply per-voice post-filter (`true`) or post-VCA on the voice sum (`false`, authentic 303 pedal behavior).
    #[serde(default)]
    pub per_voice: bool,
    /// 17-knot transfer curve indexed uniformly over compressed amplitude `s = x / (1 + |x|) in [-1, +1]`.
    #[serde(default = "default_waveshaper_curve")]
    pub curve: [f32; WAVESHAPER_POINTS],
}

impl Default for WaveshaperSpec {
    fn default() -> Self {
        Self {
            mix: 0.0,
            pre_gain: 1.0,
            bias: 0.0,
            pre_hpf_hz: 30.0,
            post_lpf_hz: 16_000.0,
            per_voice: false,
            curve: default_waveshaper_curve(),
        }
    }
}

/// Post-voice master bus effects chain specification.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MasterFxSpec {
    /// Fixed spectral tilt / body EQ (low shelf gain in dB @ 160 Hz, mid peak gain dB, mid freq Hz, high shelf dB @ 4.5 kHz).
    pub low_shelf_db: f32,
    pub mid_peak_db: f32,
    pub mid_peak_hz: f32,
    pub high_shelf_db: f32,

    /// Master / post-voice asymmetric overdrive.
    pub drive_amount: f32,
    pub drive_asymmetry: f32,
    pub drive_mix: f32,

    /// Stereo BBD Chorus / Ensemble dimension expander.
    pub chorus_mix: f32,
    pub chorus_rate_hz: f32,
    pub chorus_depth_ms: f32,

    /// Stereo Ping-Pong Delay.
    pub delay_mix: f32,
    pub delay_time_ms: f32,
    pub delay_feedback: f32,

    /// 4-Channel FDN Hall/Plate Reverb.
    pub reverb_mix: f32,
    pub reverb_decay: f32,
    pub reverb_damping: f32,
}

impl Default for MasterFxSpec {
    fn default() -> Self {
        Self {
            low_shelf_db: 0.0,
            mid_peak_db: 0.0,
            mid_peak_hz: 1200.0,
            high_shelf_db: 0.0,
            drive_amount: 1.0,
            drive_asymmetry: 0.0,
            drive_mix: 0.0,
            chorus_mix: 0.0,
            chorus_rate_hz: 0.85,
            chorus_depth_ms: 3.2,
            delay_mix: 0.0,
            delay_time_ms: 280.0,
            delay_feedback: 0.25,
            reverb_mix: 0.0,
            reverb_decay: 0.45,
            reverb_damping: 0.4,
        }
    }
}

/// Complete self-contained compiled synthesizer preset (`PatchSpec`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchSpec {
    pub name: String,
    pub category: String,
    pub source_family_hint: String,
    pub voice_mode: VoiceMode,
    /// Portamento / legato RC pitch slide time in milliseconds (`0.0..=300.0`).
    pub glide_ms: f32,
    /// Master output gain (`0.05..=2.5`) calibrated to match target RMS loudness.
    pub master_gain: f32,
    /// Velocity to amplitude sensitivity (`0.0` = constant organ/303 VCA, `1.0` = full linear dynamic range).
    pub amp_vel_sens: f32,
    /// Accent extra VCA boost when velocity > 100 (`0.0..=1.0`).
    pub accent_gain_boost: f32,
    pub generator: VoiceGeneratorSpec,
    #[serde(default)]
    pub transient: TransientNoiseSpec,
    pub filter: FilterSpec,
    pub amp_env: AdsrSpec,
    pub mod_env: AdsrSpec,
    #[serde(default)]
    pub lfo: LfoSpec,
    #[serde(default)]
    pub waveshaper: WaveshaperSpec,
    #[serde(default)]
    pub fx: MasterFxSpec,
    /// Optional Signals & Sorcery official 24/44 category mapping, track role, and two-tier deduplication signature.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<PatchProvenance>,
}
