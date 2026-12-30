//! Polyphonic & Monophonic-Legato Realtime Synthesizer Engine (`SimulacrumEngine`).
//! Zero heap allocations occur inside `midi_event` or `process_block`.

use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::TAU;

use crate::dsp::{
    clamp_sample_rate, fast_tanh, poly_blep, Biquad, CurvedAdsr, MasterBus, MipWavetableBank,
    NonlinearWaveshaper, PreparedAdsr, PreparedFilter, PreparedMasterFx, PreparedWaveshaper, Rng32,
    TuningTable, VoiceFilter,
};
use crate::math::{exp2_f32, exp_f32, fast_exp2_f32, fast_sin_f32, fract_f64, powf_f32, sqrt_f32};
use crate::patch::{
    AdsrSpec, FilterSpec, FilterTopology, FmGroupSpec, HarmonicFrame, PatchSpec, VirtualAnalogSpec,
    VoiceGeneratorSpec, VoiceMode, WaveshaperSpec, WavetableSpec,
};

pub const MAX_VOICES: usize = 16;
pub const MAX_UNISON: usize = 5;

/// Live macro offsets driven by MIDI CCs (`-1.0..=+1.0`, default `0.0`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MacroState {
    pub cutoff: f32,
    pub resonance: f32,
    pub env_mod: f32,
    pub attack: f32,
    pub decay_release: f32,
    pub drive: f32,
    pub reverb: f32,
    pub chorus: f32,
}

#[derive(Clone)]
struct Voice {
    active: bool,
    held: bool,
    sustained: bool,
    channel: u8,
    note: u8,
    velocity: f32,
    poly_pressure: f32,
    is_accent: bool,
    age: u64,

    current_note: f32,
    target_note: f32,
    analog_drift_semi: f32,

    phases: [f32; MAX_UNISON],
    osc2_phases: [f32; MAX_UNISON],
    sub_phase: f32,

    fm_phases: [f32; 4],
    fm_envs: [CurvedAdsr; 4],
    fm_op0_prev: f32,

    amp_env: CurvedAdsr,
    mod_env: CurvedAdsr,
    accent_cap: f32,
    transient_env: f32,
    chirp_env: f32,
    lfo_phase: f64,
    lfo_fade: f32,

    noise_bp: Biquad,
    filter_l: VoiceFilter,
    filter_r: VoiceFilter,
    shaper_l: NonlinearWaveshaper,
    shaper_r: NonlinearWaveshaper,
    rng: Rng32,
}

impl Voice {
    fn new(sample_rate: f32, seed: u32) -> Self {
        let mut rng = Rng32::new(seed);
        let drift = rng.next_f32() * 0.08;
        Self {
            active: false,
            held: false,
            sustained: false,
            channel: 0,
            note: 60,
            velocity: 0.0,
            poly_pressure: 0.0,
            is_accent: false,
            age: 0,
            current_note: 60.0,
            target_note: 60.0,
            analog_drift_semi: drift,
            phases: [0.0, 0.21, 0.47, 0.73, 0.89],
            osc2_phases: [0.13, 0.37, 0.61, 0.83, 0.07],
            sub_phase: 0.0,
            fm_phases: [0.0; 4],
            fm_envs: [
                CurvedAdsr::new(sample_rate),
                CurvedAdsr::new(sample_rate),
                CurvedAdsr::new(sample_rate),
                CurvedAdsr::new(sample_rate),
            ],
            fm_op0_prev: 0.0,
            amp_env: CurvedAdsr::new(sample_rate),
            mod_env: CurvedAdsr::new(sample_rate),
            accent_cap: 0.0,
            transient_env: 0.0,
            chirp_env: 0.0,
            lfo_phase: fract_f64(f64::from(seed) * 0.137),
            lfo_fade: 0.0,
            noise_bp: Biquad::default(),
            filter_l: VoiceFilter::new(sample_rate),
            filter_r: VoiceFilter::new(sample_rate),
            shaper_l: NonlinearWaveshaper::new(sample_rate),
            shaper_r: NonlinearWaveshaper::new(sample_rate),
            rng,
        }
    }

    fn reset(&mut self) {
        self.active = false;
        self.held = false;
        self.sustained = false;
        self.poly_pressure = 0.0;
        self.accent_cap = 0.0;
        self.transient_env = 0.0;
        self.chirp_env = 0.0;
        self.fm_op0_prev = 0.0;
        self.filter_l.reset();
        self.filter_r.reset();
        self.shaper_l.reset();
        self.shaper_r.reset();
        self.noise_bp.reset();
    }

    fn set_sample_rate(&mut self, sample_rate: f32, bandpass_hz: f32) {
        for e in &mut self.fm_envs {
            e.set_sample_rate(sample_rate);
        }
        self.amp_env.set_sample_rate(sample_rate);
        self.mod_env.set_sample_rate(sample_rate);
        self.filter_l.set_sample_rate(sample_rate);
        self.filter_r.set_sample_rate(sample_rate);
        self.shaper_l.set_sample_rate(sample_rate);
        self.shaper_r.set_sample_rate(sample_rate);
        self.noise_bp
            .set_peaking(sample_rate, bandpass_hz, 1.4, 9.0);
    }
    fn reseed(&mut self, seed: u32) {
        let mut rng = Rng32::new(seed);
        self.analog_drift_semi = rng.next_f32() * 0.08;
        self.rng = rng;
        self.lfo_phase = fract_f64(f64::from(seed) * 0.137);
    }
}

/// Complete realtime-safe Simulacrum synthesizer instance.
pub struct SimulacrumEngine {
    sample_rate: f32,
    base_seed: u32,
    polyphony_limit: usize,
    patch: PatchSpec,
    wt_bank: MipWavetableBank,
    tuning: TuningTable,
    voices: Vec<Voice>,
    mono_stack: [(u8, u8, u8); 16],
    mono_stack_len: usize,
    note_counter: u64,
    pitch_bend_semitones: f32,
    pitch_bend_range_semi: f32,
    mpe_enabled: bool,
    channel_bend_norm: [f32; 16],
    channel_pressure: [f32; 16],
    channel_timbre: [f32; 16],
    sustain_pedal: bool,
    macros: MacroState,
    bus_shaper_l: NonlinearWaveshaper,
    bus_shaper_r: NonlinearWaveshaper,
    master_bus: MasterBus,
}

impl SimulacrumEngine {
    pub fn new(sample_rate: f32) -> Self {
        Self::with_seed(sample_rate, 0x1234_5678)
    }

    /// Creates a deterministic synthesizer instance seeded with `base_seed`.
    pub fn with_seed(sample_rate: f32, base_seed: u32) -> Self {
        let sr = clamp_sample_rate(sample_rate);
        let default_patch = Self::default_patch();
        let wt_bank = Self::compile_wt_bank(&default_patch);
        let mut voices = Vec::with_capacity(MAX_VOICES);
        for i in 0..MAX_VOICES {
            voices.push(Voice::new(
                sr,
                base_seed ^ (i as u32 + 1).wrapping_mul(0x9E37_79B9),
            ));
        }
        let mut master_bus = MasterBus::new(sr);
        master_bus.update_eq(&default_patch.fx);

        Self {
            sample_rate: sr,
            base_seed,
            polyphony_limit: MAX_VOICES,
            patch: default_patch,
            wt_bank,
            tuning: TuningTable::default(),
            voices,
            mono_stack: [(0, 0, 0); 16],
            mono_stack_len: 0,
            note_counter: 0,
            pitch_bend_semitones: 0.0,
            pitch_bend_range_semi: 2.0,
            mpe_enabled: false,
            channel_bend_norm: [0.0; 16],
            channel_pressure: [0.0; 16],
            channel_timbre: [0.0; 16],
            sustain_pedal: false,
            macros: MacroState::default(),
            bus_shaper_l: NonlinearWaveshaper::new(sr),
            bus_shaper_r: NonlinearWaveshaper::new(sr),
            master_bus,
        }
    }

    pub fn default_patch() -> PatchSpec {
        PatchSpec {
            name: "Init Simulacrum Saw".to_string(),
            category: "Lead".to_string(),
            source_family_hint: "init".to_string(),
            voice_mode: VoiceMode::Polyphonic,
            glide_ms: 0.0,
            master_gain: 0.45,
            amp_vel_sens: 0.65,
            accent_gain_boost: 0.0,
            generator: VoiceGeneratorSpec::VirtualAnalog(VirtualAnalogSpec {
                osc1_saw_pulse: 0.0,
                osc1_pulse_width: 0.5,
                pwm_depth: 0.0,
                osc2_level: 0.45,
                osc2_shape: 0.0,
                osc2_semitones: 0.0,
                osc2_detune_cents: 9.0,
                sub_level: 0.15,
                unison_voices: 2,
                unison_detune_cents: 12.0,
                stereo_spread: 0.5,
                analog_drift_cents: 3.0,
                phase_reset: false,
            }),
            transient: Default::default(),
            filter: FilterSpec {
                topology: FilterTopology::ZdfLadder4Pole,
                cutoff_hz: 2400.0,
                resonance: 0.25,
                svf_morph: 0.0,
                drive: 1.2,
                keytrack: 0.7,
                env_mod_octaves: 2.2,
                vel_mod_octaves: 1.0,
                accent_sweep_octaves: 0.0,
                lfo_mod_octaves: 0.0,
            },
            amp_env: AdsrSpec {
                attack_ms: 5.0,
                decay_ms: 350.0,
                sustain: 0.75,
                release_ms: 180.0,
                curve: 0.35,
            },
            mod_env: AdsrSpec {
                attack_ms: 3.0,
                decay_ms: 280.0,
                sustain: 0.2,
                release_ms: 160.0,
                curve: 0.3,
            },
            lfo: Default::default(),
            waveshaper: WaveshaperSpec::default(),
            fx: Default::default(),
            provenance: None,
        }
    }

    fn compile_wt_bank(patch: &PatchSpec) -> MipWavetableBank {
        match &patch.generator {
            VoiceGeneratorSpec::Wavetable(wt) => MipWavetableBank::from_frames(&wt.frames),
            VoiceGeneratorSpec::HybridWtVa { wavetable, .. } => {
                MipWavetableBank::from_frames(&wavetable.frames)
            }
            _ => MipWavetableBank::from_frames(&[HarmonicFrame {
                magnitudes: vec![1.0],
                phases: Vec::new(),
            }]),
        }
    }

    /// Loads a `PatchSpec` (pre-computing bandlimited wavetable mipmaps and biquad coefficients).
    pub fn load_patch(&mut self, patch: PatchSpec) {
        self.wt_bank = Self::compile_wt_bank(&patch);
        self.master_bus.update_eq(&patch.fx);
        for v in &mut self.voices {
            v.noise_bp
                .set_peaking(self.sample_rate, patch.transient.bandpass_hz, 1.4, 9.0);
        }
        self.patch = patch;
        self.all_sound_off();
    }

    /// Parses and loads a `PatchSpec` from JSON bytes (also unwraps optional 60-byte `.fxp` chunk headers).
    pub fn load_patch_bytes(&mut self, bytes: &[u8]) -> Result<(), String> {
        let payload = if bytes.len() > 60 && &bytes[0..4] == b"CcnK" {
            &bytes[60..]
        } else {
            bytes
        };
        let trimmed = match payload.iter().position(|&b| b == 0) {
            Some(nul) => &payload[..nul],
            None => payload,
        };
        let spec: PatchSpec =
            serde_json::from_slice(trimmed).map_err(|e| format!("Invalid PatchSpec JSON: {e}"))?;
        self.load_patch(spec);
        Ok(())
    }

    pub fn patch(&self) -> &PatchSpec {
        &self.patch
    }

    /// Returns the active clamped sample rate in Hz (`4_000.0..=768_000.0`).
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Switches the engine's sample rate in place (`4_000.0..=768_000.0` Hz), updating all voice
    /// filters, envelopes, waveshapers, and master bus delay/reverb buffers while preserving the loaded patch.
    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        let sr = clamp_sample_rate(sample_rate);
        if (self.sample_rate - sr).abs() < 1e-3 {
            return;
        }
        self.sample_rate = sr;
        let bp_hz = self.patch.transient.bandpass_hz;
        for v in &mut self.voices {
            v.set_sample_rate(sr, bp_hz);
        }
        self.bus_shaper_l.set_sample_rate(sr);
        self.bus_shaper_r.set_sample_rate(sr);
        self.master_bus.set_sample_rate(sr, &self.patch.fx);
        self.all_sound_off();
    }

    pub fn set_polyphony(&mut self, voices: usize) {
        self.polyphony_limit = voices.clamp(1, MAX_VOICES);
    }

    /// Resets all voices, FX buffers, and PRNG states deterministically from `base_seed`.
    pub fn reseed(&mut self, base_seed: u32) {
        self.base_seed = base_seed;
        self.note_counter = 0;
        self.all_sound_off();
        for (i, v) in self.voices.iter_mut().enumerate() {
            v.reseed(base_seed ^ (i as u32 + 1).wrapping_mul(0x9E37_79B9));
        }
    }

    /// Installs a custom 128-note microtonal [`TuningTable`].
    pub fn set_tuning_table(&mut self, tuning: TuningTable) {
        self.tuning = tuning;
    }

    /// Returns the active [`TuningTable`].
    pub fn tuning_table(&self) -> &TuningTable {
        &self.tuning
    }

    /// Sets the A4 concert pitch reference in Hz (`100.0..=1760.0`, default `440.0` Hz), keeping scale intervals.
    pub fn set_concert_pitch_hz(&mut self, a4_hz: f32) {
        if a4_hz.is_finite() {
            self.tuning.a4_hz = a4_hz.clamp(100.0, 1_760.0);
        }
    }

    /// Enables or disables MIDI Polyphonic Expression (MPE) per-channel routing and sets the pitch-bend range
    /// in semitones (for example `48.0` semitones in MPE mode, or `2.0` / `12.0` in standard MIDI mode).
    pub fn set_mpe_mode(&mut self, enabled: bool, pitch_bend_range_semitones: f32) {
        self.mpe_enabled = enabled;
        if pitch_bend_range_semitones.is_finite() {
            self.pitch_bend_range_semi = pitch_bend_range_semitones.clamp(0.0, 96.0);
        }
    }

    /// Whether MPE per-channel expression mode is active.
    pub fn mpe_enabled(&self) -> bool {
        self.mpe_enabled
    }

    pub fn all_notes_off(&mut self) {
        self.mono_stack_len = 0;
        self.sustain_pedal = false;
        for v in &mut self.voices {
            if v.active {
                v.held = false;
                v.sustained = false;
                v.amp_env.release();
                v.mod_env.release();
                for e in &mut v.fm_envs {
                    e.release();
                }
            }
        }
    }

    pub fn all_sound_off(&mut self) {
        self.mono_stack_len = 0;
        self.sustain_pedal = false;
        self.macros = MacroState::default();
        self.pitch_bend_semitones = 0.0;
        self.channel_bend_norm = [0.0; 16];
        self.channel_pressure = [0.0; 16];
        self.channel_timbre = [0.0; 16];
        for v in &mut self.voices {
            v.reset();
        }
        self.bus_shaper_l.reset();
        self.bus_shaper_r.reset();
        self.master_bus.reset();
    }

    /// Handles raw 3-byte MIDI event on the realtime thread with zero allocations.
    pub fn midi_event(&mut self, status: u8, data1: u8, data2: u8) {
        let cmd = status & 0xF0;
        let ch = status & 0x0F;
        match cmd {
            0x90 => {
                if data2 == 0 {
                    self.note_off(ch, data1);
                } else {
                    self.note_on(ch, data1, data2);
                }
            }
            0x80 => self.note_off(ch, data1),
            0xA0 => {
                let note = data1 & 0x7F;
                let press = (data2.min(127) as f32) / 127.0;
                for v in &mut self.voices {
                    if v.active && v.note == note && (!self.mpe_enabled || v.channel == ch) {
                        v.poly_pressure = press;
                    }
                }
            }
            0xD0 => {
                self.channel_pressure[ch as usize] = (data1.min(127) as f32) / 127.0;
            }
            0xE0 => {
                let raw = ((data2 as i32) << 7) | (data1 as i32);
                let norm = (((raw - 8192) as f32) / 8192.0).clamp(-1.0, 1.0);
                self.channel_bend_norm[ch as usize] = norm;
                self.pitch_bend_semitones = norm * self.pitch_bend_range_semi;
            }
            0xB0 => {
                if self.mpe_enabled && ch > 0 && data1 == 74 {
                    self.channel_timbre[ch as usize] = (data2 as f32 / 63.5) - 1.0;
                } else {
                    self.control_change(data1, data2);
                }
            }
            _ => {}
        }
    }

    fn control_change(&mut self, cc: u8, val: u8) {
        let bipolar = (val as f32 / 63.5) - 1.0;
        match cc {
            1 | 75 => self.macros.env_mod = bipolar,
            64 => {
                let down = val >= 64;
                if self.sustain_pedal && !down {
                    for v in &mut self.voices {
                        if v.sustained && !v.held {
                            v.sustained = false;
                            v.amp_env.release();
                            v.mod_env.release();
                            for e in &mut v.fm_envs {
                                e.release();
                            }
                        }
                    }
                }
                self.sustain_pedal = down;
            }
            71 => self.macros.resonance = bipolar,
            72 => self.macros.decay_release = bipolar,
            73 => self.macros.attack = bipolar,
            74 => self.macros.cutoff = bipolar,
            91 => self.macros.reverb = bipolar,
            93 => self.macros.chorus = bipolar,
            94 => self.macros.drive = bipolar,
            120 => self.all_sound_off(),
            123 => self.all_notes_off(),
            _ => {}
        }
    }

    fn note_on(&mut self, ch: u8, note: u8, vel: u8) {
        let note = note & 0x7F;
        let tuned_target = self.tuning.semitones[note as usize];
        self.note_counter = self.note_counter.wrapping_add(1);
        let vel_norm = (vel.clamp(1, 127) as f32) / 127.0;
        let is_accent = vel > 100;

        match self.patch.voice_mode {
            VoiceMode::MonoLegatoAcid | VoiceMode::MonoRetrigger => {
                let was_holding = self.mono_stack_len > 0;
                // Push onto mono stack (evicting duplicate or oldest)
                self.mono_stack_push(ch, note, vel);
                let v = &mut self.voices[0];
                let prev_note = if v.active {
                    v.current_note
                } else {
                    tuned_target
                };
                v.channel = ch;
                v.note = note;
                v.target_note = tuned_target;
                v.velocity = vel_norm;
                v.poly_pressure = 0.0;
                v.is_accent = is_accent;
                v.held = true;
                v.sustained = false;
                v.age = self.note_counter;

                let legato_slide =
                    self.patch.voice_mode == VoiceMode::MonoLegatoAcid && was_holding && v.active;
                if legato_slide {
                    // Authentic 303 slide: do NOT retrigger envelopes; glide from previous pitch!
                    v.current_note = prev_note;
                    if is_accent {
                        v.accent_cap = (v.accent_cap + 0.75).min(1.35);
                    }
                } else {
                    v.current_note = if self.patch.glide_ms > 1.0 && v.active {
                        prev_note
                    } else {
                        tuned_target
                    };
                    let was_active = v.active;
                    v.active = true;
                    Self::trigger_voice_envelopes(
                        v,
                        &self.patch,
                        self.sample_rate,
                        !was_active,
                        is_accent,
                    );
                }
            }
            VoiceMode::Polyphonic => {
                let limit = self.polyphony_limit.min(MAX_VOICES);
                let mut chosen = None;
                // In MPE mode, if a member channel (>0) already has an active voice, reuse/glide it per MPE spec
                if self.mpe_enabled && ch > 0 {
                    for (i, v) in self.voices[..limit].iter().enumerate() {
                        if v.active && v.channel == ch && v.held {
                            chosen = Some(i);
                            break;
                        }
                    }
                }
                if chosen.is_none() {
                    for (i, v) in self.voices[..limit].iter().enumerate() {
                        if !v.active {
                            chosen = Some(i);
                            break;
                        }
                    }
                }
                if chosen.is_none() {
                    // Steal quietest releasing voice, else oldest active voice
                    let mut best_idx = 0;
                    let mut best_score = f32::MAX;
                    for (i, v) in self.voices[..limit].iter().enumerate() {
                        let hold_penalty = if v.held { 10.0 } else { 0.0 };
                        let score = v.amp_env.level() + hold_penalty + (v.age as f32 * 1e-9);
                        if score < best_score {
                            best_score = score;
                            best_idx = i;
                        }
                    }
                    chosen = Some(best_idx);
                }
                let idx = chosen.unwrap_or(0);
                let v = &mut self.voices[idx];
                let was_active = v.active;
                v.channel = ch;
                v.note = note;
                v.target_note = tuned_target;
                v.current_note = if self.patch.glide_ms > 1.0 && was_active {
                    v.current_note
                } else {
                    tuned_target
                };
                v.velocity = vel_norm;
                v.poly_pressure = 0.0;
                v.is_accent = is_accent;
                v.held = true;
                v.sustained = false;
                v.active = true;
                v.age = self.note_counter;
                Self::trigger_voice_envelopes(
                    v,
                    &self.patch,
                    self.sample_rate,
                    !was_active,
                    is_accent,
                );
            }
        }
    }

    fn trigger_voice_envelopes(
        v: &mut Voice,
        patch: &PatchSpec,
        sample_rate: f32,
        cold_start: bool,
        is_accent: bool,
    ) {
        let reset_phase = match &patch.generator {
            VoiceGeneratorSpec::Wavetable(wt) => wt.phase_reset,
            VoiceGeneratorSpec::VirtualAnalog(va) => va.phase_reset,
            VoiceGeneratorSpec::FmOperators(_) => true,
            VoiceGeneratorSpec::HybridWtVa { wavetable, .. } => wavetable.phase_reset,
        };
        if reset_phase || cold_start {
            v.phases = [0.0, 0.21, 0.47, 0.73, 0.89];
            v.osc2_phases = [0.13, 0.37, 0.61, 0.83, 0.07];
            v.sub_phase = 0.0;
            v.fm_phases = [0.0; 4];
            v.fm_op0_prev = 0.0;
        }
        if cold_start {
            v.filter_l.reset();
            v.filter_r.reset();
            v.shaper_l.reset();
            v.shaper_r.reset();
        }
        v.amp_env.trigger(cold_start);
        v.mod_env.trigger(cold_start);
        for e in &mut v.fm_envs {
            e.trigger(cold_start);
        }
        v.transient_env = 1.0;
        v.chirp_env = 1.0;
        v.lfo_fade = 0.0;
        v.noise_bp
            .set_peaking(sample_rate, patch.transient.bandpass_hz, 1.4, 9.0);
        if is_accent {
            v.accent_cap = (v.accent_cap * 0.4 + 1.0).min(1.4);
        } else {
            v.accent_cap *= 0.25;
        }
    }

    fn note_off(&mut self, ch: u8, note: u8) {
        let note = note & 0x7F;
        match self.patch.voice_mode {
            VoiceMode::MonoLegatoAcid | VoiceMode::MonoRetrigger => {
                self.mono_stack_remove(ch, note);
                if self.mono_stack_len > 0 {
                    let (prev_ch, prev_note, _prev_vel) = self.mono_stack[self.mono_stack_len - 1];
                    let v = &mut self.voices[0];
                    v.channel = prev_ch;
                    v.note = prev_note;
                    v.target_note = self.tuning.semitones[prev_note as usize];
                } else {
                    let v = &mut self.voices[0];
                    v.held = false;
                    if self.sustain_pedal {
                        v.sustained = true;
                    } else {
                        v.amp_env.release();
                        v.mod_env.release();
                        for e in &mut v.fm_envs {
                            e.release();
                        }
                    }
                }
            }
            VoiceMode::Polyphonic => {
                for v in &mut self.voices {
                    let ch_match = !self.mpe_enabled || v.channel == ch;
                    if v.active && v.held && v.note == note && ch_match {
                        v.held = false;
                        if self.sustain_pedal {
                            v.sustained = true;
                        } else {
                            v.amp_env.release();
                            v.mod_env.release();
                            for e in &mut v.fm_envs {
                                e.release();
                            }
                        }
                    }
                }
            }
        }
    }

    fn mono_stack_push(&mut self, ch: u8, note: u8, vel: u8) {
        self.mono_stack_remove(ch, note);
        if self.mono_stack_len == self.mono_stack.len() {
            self.mono_stack.copy_within(1.., 0);
            self.mono_stack_len -= 1;
        }
        self.mono_stack[self.mono_stack_len] = (ch, note, vel);
        self.mono_stack_len += 1;
    }

    fn mono_stack_remove(&mut self, ch: u8, note: u8) {
        let mut w = 0;
        for r in 0..self.mono_stack_len {
            let (rch, rnote, _) = self.mono_stack[r];
            let matches = rnote == note && (!self.mpe_enabled || rch == ch);
            if !matches {
                self.mono_stack[w] = self.mono_stack[r];
                w += 1;
            }
        }
        self.mono_stack_len = w;
    }

    /// Renders `out_l.len()` stereo frames with zero allocations.
    pub fn process_block(&mut self, out_l: &mut [f32], out_r: &mut [f32]) {
        let frames = out_l.len().min(out_r.len());
        out_l[..frames].fill(0.0);
        out_r[..frames].fill(0.0);

        let sr = self.sample_rate;
        let inv_sr = 1.0 / sr;

        // Effective macro-modulated envelopes & FX (precomputed once per block)
        let atk_scale = powf_f32(2.0, self.macros.attack * 1.5);
        let dec_scale = powf_f32(2.0, self.macros.decay_release * 1.5);
        let mut amp_env_spec = self.patch.amp_env;
        amp_env_spec.attack_ms *= atk_scale;
        amp_env_spec.decay_ms *= dec_scale;
        amp_env_spec.release_ms *= dec_scale;
        let amp_env_prep = PreparedAdsr::new(sr, &amp_env_spec, 1.0);

        let mut mod_env_spec = self.patch.mod_env;
        mod_env_spec.attack_ms *= atk_scale;
        mod_env_spec.decay_ms *= dec_scale;
        mod_env_spec.release_ms *= dec_scale;
        let mod_env_prep = PreparedAdsr::new(sr, &mod_env_spec, 1.0);
        // Authentic 303 accent shortens filter envelope decay to snappy ~180 ms
        let mut accent_mod_spec = mod_env_spec;
        accent_mod_spec.decay_ms = accent_mod_spec.decay_ms.min(185.0);
        accent_mod_spec.sustain = 0.0;
        let accent_mod_prep = PreparedAdsr::new(sr, &accent_mod_spec, 1.0);

        let glide_coeff = if self.patch.glide_ms > 0.5 {
            1.0 - exp_f32(-1.0 / ((self.patch.glide_ms * 0.001) * sr).max(1.0))
        } else {
            1.0
        };

        let trans_decay = if self.patch.transient.attack_burst_ms > 0.5 {
            exp_f32(-1.0 / ((self.patch.transient.attack_burst_ms * 0.001) * sr).max(1.0))
        } else {
            0.0
        };
        let chirp_decay = exp_f32(-1.0 / (0.007 * sr).max(1.0));
        let accent_cap_decay = exp_f32(-1.0 / (0.160 * sr).max(1.0));
        let lfo_fade_inc = if self.patch.lfo.delay_onset_ms > 1.0 {
            1.0 / ((self.patch.lfo.delay_onset_ms * 0.001) * sr)
        } else {
            1.0
        };
        let lfo_phase_inc = f64::from(self.patch.lfo.rate_hz) / f64::from(sr);
        let lfo_shape = self.patch.lfo.shape.clamp(0.0, 1.0);
        let vib_scale = self.patch.lfo.pitch_vibrato_cents * 0.01;
        let trem_amt = self.patch.lfo.amp_tremolo.clamp(0.0, 0.9);
        let noise_active = self.patch.transient.sustain_noise_level > 1e-4
            || self.patch.transient.attack_burst_level > 1e-4;

        let limit = match self.patch.voice_mode {
            VoiceMode::Polyphonic => self.polyphony_limit.min(MAX_VOICES),
            VoiceMode::MonoRetrigger | VoiceMode::MonoLegatoAcid => 1,
        };

        let mut eff_shaper = self.patch.waveshaper;
        let mut eff_fx = self.patch.fx;
        if self.macros.drive.abs() > 1e-3 {
            if eff_shaper.mix > 1e-3 {
                eff_shaper.pre_gain =
                    (eff_shaper.pre_gain * powf_f32(2.0, self.macros.drive * 1.5)).clamp(0.5, 64.0);
            } else {
                eff_fx.drive_mix = (eff_fx.drive_mix + self.macros.drive * 0.5).clamp(0.0, 1.0);
                eff_fx.drive_amount =
                    (eff_fx.drive_amount * powf_f32(2.0, self.macros.drive)).clamp(1.0, 12.0);
            }
        }
        if self.macros.chorus.abs() > 1e-3 {
            eff_fx.chorus_mix = (eff_fx.chorus_mix + self.macros.chorus * 0.5).clamp(0.0, 1.0);
        }
        if self.macros.reverb.abs() > 1e-3 {
            eff_fx.reverb_mix = (eff_fx.reverb_mix + self.macros.reverb * 0.4).clamp(0.0, 1.0);
        }
        let shaper_prep = PreparedWaveshaper::new(sr, &eff_shaper);
        let fx_prep = PreparedMasterFx::new(sr, &eff_fx);

        let mut f_spec = self.patch.filter;
        if self.macros.resonance.abs() > 1e-3 {
            f_spec.resonance = (f_spec.resonance + self.macros.resonance * 0.4).clamp(0.0, 0.985);
        }
        let filter_prep = PreparedFilter::new(sr, &f_spec);
        let filter_env_scale = self.patch.filter.env_mod_octaves + self.macros.env_mod * 2.5;
        let filter_macro_cutoff = self.macros.cutoff * 3.0;
        let is_acid_mono = self.patch.voice_mode == VoiceMode::MonoLegatoAcid;
        let per_voice_shaper = eff_shaper.per_voice && shaper_prep.active;

        // Precompute unison tables once per block for the active generator topology.
        let wt_prep = match &self.patch.generator {
            VoiceGeneratorSpec::Wavetable(wt) => Some(PreparedWtBlock::new(wt)),
            VoiceGeneratorSpec::HybridWtVa { wavetable, .. } => {
                Some(PreparedWtBlock::new(wavetable))
            }
            _ => None,
        };
        let va_prep = match &self.patch.generator {
            VoiceGeneratorSpec::VirtualAnalog(va) => Some(PreparedVaBlock::new(va)),
            VoiceGeneratorSpec::HybridWtVa { va, .. } => Some(PreparedVaBlock::new(va)),
            _ => None,
        };

        let a4_hz = self.tuning.a4_hz;
        let mpe_enabled = self.mpe_enabled;
        let bend_range = self.pitch_bend_range_semi;
        let global_bend = self.pitch_bend_semitones;
        let ch0_bend = self.channel_bend_norm[0];
        let filter_cutoff_base = self.patch.filter.cutoff_hz;
        let filter_keytrack = self.patch.filter.keytrack;
        let filter_vel_mod = self.patch.filter.vel_mod_octaves;
        let filter_acc_mod = self.patch.filter.accent_sweep_octaves;
        let filter_lfo_mod = self.patch.filter.lfo_mod_octaves;
        let amp_vel_sens = self.patch.amp_vel_sens;
        let accent_gain_boost = self.patch.accent_gain_boost;
        let pitch_chirp_semi = self.patch.transient.pitch_chirp_semitones;
        let sus_noise = self.patch.transient.sustain_noise_level;
        let atk_burst = self.patch.transient.attack_burst_level;

        // Render one active voice across the whole block to keep filter, envelope, and phase
        // state hot in registers and hoist per-voice invariants out of the sample loop.
        for v in &mut self.voices[..limit] {
            if !v.active {
                continue;
            }

            let active_mod_prep = if v.is_accent && is_acid_mono {
                &accent_mod_prep
            } else {
                &mod_env_prep
            };
            let voice_drift_mult = match &self.patch.generator {
                VoiceGeneratorSpec::VirtualAnalog(va)
                | VoiceGeneratorSpec::HybridWtVa { va, .. } => {
                    exp2_f32((v.analog_drift_semi * va.analog_drift_cents * 0.12) * (1.0 / 12.0))
                }
                _ => 1.0,
            };
            let fm_preps: [PreparedAdsr; 4] = match &self.patch.generator {
                VoiceGeneratorSpec::FmOperators(fm) => {
                    let key_above = ((v.current_note - 48.0) / 36.0).clamp(0.0, 2.0);
                    core::array::from_fn(|i| {
                        let rs = 1.0 + fm.ops[i].key_rate_scale * key_above * 2.0;
                        PreparedAdsr::new(sr, &fm.ops[i].env, rs)
                    })
                }
                _ => [amp_env_prep; 4],
            };

            let voice_bend_semi = if mpe_enabled && v.channel > 0 {
                ch0_bend * 2.0 + self.channel_bend_norm[v.channel as usize] * bend_range
            } else {
                global_bend
            };
            let voice_pressure = v
                .poly_pressure
                .max(self.channel_pressure[v.channel as usize]);
            let voice_timbre = if mpe_enabled && v.channel > 0 {
                self.channel_timbre[v.channel as usize]
            } else {
                0.0
            };
            let vel_gain = (1.0 - amp_vel_sens) + amp_vel_sens * v.velocity;
            let press_gain = 1.0 + 0.25 * voice_pressure;
            let vel_press_gain = vel_gain * press_gain;
            let filter_const_oct = filter_vel_mod * v.velocity
                + filter_macro_cutoff
                + voice_timbre * 2.5
                + voice_pressure * 0.75;

            let mut last_pitch_note = f32::NAN;
            let mut last_base_hz = 0.0f32;
            let mut last_total_oct = f32::NAN;
            let mut last_fc = filter_cutoff_base;

            for n in 0..frames {
                let amp_e = v.amp_env.tick_prepared(&amp_env_prep);
                if !v.amp_env.is_active() {
                    v.active = false;
                    break;
                }

                let mod_e = v.mod_env.tick_prepared(active_mod_prep);
                v.accent_cap *= accent_cap_decay;

                // Pitch glide + vibrato + attack chirp
                v.current_note += (v.target_note - v.current_note) * glide_coeff;
                v.lfo_phase += lfo_phase_inc;
                if v.lfo_phase >= 1.0 {
                    v.lfo_phase -= 1.0;
                }
                v.lfo_fade = (v.lfo_fade + lfo_fade_inc).min(1.0);
                let lfo_phase32 = v.lfo_phase as f32;
                let lfo_sine = fast_sin_f32(lfo_phase32 * TAU);
                let lfo_tri = 1.0 - 4.0 * (lfo_phase32 - 0.5).abs();
                let lfo_raw = if lfo_shape <= 0.5 {
                    let t = lfo_shape * 2.0;
                    lfo_sine * (1.0 - t) + lfo_tri * t
                } else {
                    let t = (lfo_shape - 0.5) * 2.0;
                    let quant = (((lfo_phase32 * 4.0) as u32) as f32 * 0.5 - 0.75).clamp(-1.0, 1.0);
                    lfo_tri * (1.0 - t) + quant * t
                };
                let lfo_sig = lfo_raw * v.lfo_fade;

                let vib_semi = vib_scale * lfo_sig;
                let chirp_semi = pitch_chirp_semi * v.chirp_env;
                v.chirp_env *= chirp_decay;

                let pitch_note = v.current_note + voice_bend_semi + vib_semi + chirp_semi;
                if pitch_note != last_pitch_note {
                    last_pitch_note = pitch_note;
                    last_base_hz = a4_hz * fast_exp2_f32((pitch_note - 69.0) * (1.0 / 12.0));
                }
                let base_hz = last_base_hz;

                // Synthesize voice generator
                let (mut sig_l, mut sig_r) = match &self.patch.generator {
                    VoiceGeneratorSpec::Wavetable(wt) => Self::render_wt_voice(
                        v,
                        wt,
                        wt_prep.as_ref().unwrap(),
                        &self.wt_bank,
                        base_hz,
                        inv_sr,
                        mod_e,
                    ),
                    VoiceGeneratorSpec::VirtualAnalog(va) => Self::render_va_voice(
                        v,
                        va,
                        va_prep.as_ref().unwrap(),
                        base_hz,
                        voice_drift_mult,
                        inv_sr,
                        lfo_sig,
                    ),
                    VoiceGeneratorSpec::FmOperators(fm) => {
                        Self::render_fm_voice(v, fm, &fm_preps, base_hz, inv_sr)
                    }
                    VoiceGeneratorSpec::HybridWtVa {
                        wavetable,
                        va,
                        va_mix,
                    } => {
                        let (wl, wr) = Self::render_wt_voice(
                            v,
                            wavetable,
                            wt_prep.as_ref().unwrap(),
                            &self.wt_bank,
                            base_hz,
                            inv_sr,
                            mod_e,
                        );
                        let (vl, vr) = Self::render_va_voice(
                            v,
                            va,
                            va_prep.as_ref().unwrap(),
                            base_hz,
                            voice_drift_mult,
                            inv_sr,
                            lfo_sig,
                        );
                        let m = va_mix.clamp(0.0, 1.0);
                        (wl * (1.0 - m) + vl * m, wr * (1.0 - m) + vr * m)
                    }
                };

                // Parallel noise + transient attack burst
                if noise_active {
                    let raw_n = v.rng.next_f32();
                    let (bp_n, _) = v.noise_bp.tick_stereo(raw_n, raw_n);
                    let n_gain = sus_noise + atk_burst * v.transient_env;
                    sig_l += bp_n * n_gain;
                    sig_r += bp_n * n_gain;
                }
                v.transient_env *= trans_decay;

                // Per-voice nonlinear ZDF filter (shared stereo tan_f32 pre-warp)
                if filter_prep.topology != FilterTopology::Bypass {
                    let key_oct = ((pitch_note - 60.0) / 12.0) * filter_keytrack;
                    let env_oct = filter_env_scale * mod_e;
                    let acc_oct = filter_acc_mod * v.accent_cap;
                    let lfo_oct = filter_lfo_mod * lfo_sig;
                    let total_oct =
                        (key_oct + env_oct + acc_oct + lfo_oct + filter_const_oct).clamp(-6.0, 8.0);
                    if total_oct != last_total_oct {
                        last_total_oct = total_oct;
                        last_fc = filter_cutoff_base * fast_exp2_f32(total_oct);
                    }
                    (sig_l, sig_r) = VoiceFilter::process_stereo_prepared(
                        &mut v.filter_l,
                        &mut v.filter_r,
                        sig_l,
                        sig_r,
                        last_fc,
                        &filter_prep,
                    );
                }

                // Optional per-voice post-filter learnable waveshaper
                if per_voice_shaper {
                    let mono_same = (sig_l - sig_r).abs() < 1e-6;
                    sig_l = v.shaper_l.process_prepared(sig_l, &shaper_prep);
                    if mono_same {
                        sig_r = sig_l;
                    } else {
                        sig_r = v.shaper_r.process_prepared(sig_r, &shaper_prep);
                    }
                }

                // VCA with velocity sensitivity, accent boost, and tremolo
                let acc_boost = if v.is_accent {
                    1.0 + accent_gain_boost * (0.4 + 0.6 * v.accent_cap)
                } else {
                    1.0
                };
                let trem = 1.0 - trem_amt * (0.5 + 0.5 * lfo_sig);
                let vca = amp_e * vel_press_gain * acc_boost * trem;

                out_l[n] += sig_l * vca;
                out_r[n] += sig_r * vca;
            }
        }

        let bus_shaper = !eff_shaper.per_voice && shaper_prep.active;
        let master_gain = self.patch.master_gain;
        for n in 0..frames {
            let mut mix_l = out_l[n];
            let mut mix_r = out_r[n];
            if bus_shaper {
                let mono_same = (mix_l - mix_r).abs() < 1e-6;
                mix_l = self.bus_shaper_l.process_prepared(mix_l, &shaper_prep);
                if mono_same {
                    mix_r = mix_l;
                } else {
                    mix_r = self.bus_shaper_r.process_prepared(mix_r, &shaper_prep);
                }
            }
            let (post_l, post_r) =
                self.master_bus
                    .tick_prepared(mix_l * master_gain, mix_r * master_gain, &fx_prep);
            out_l[n] = post_l;
            out_r[n] = post_r;
        }
    }

    #[inline]
    fn render_wt_voice(
        v: &mut Voice,
        wt: &WavetableSpec,
        prep: &PreparedWtBlock,
        bank: &MipWavetableBank,
        base_hz: f32,
        inv_sr: f32,
        mod_e: f32,
    ) -> (f32, f32) {
        let u_count = prep.u_count;
        let frame_pos = (wt.frame_pos + wt.env_to_frame * mod_e).clamp(0.0, 1.0);

        if u_count == 1 {
            let dt = (base_hz * inv_sr).clamp(1e-6, 0.48);
            let s = bank.sample(v.phases[0], dt, frame_pos);
            v.phases[0] += dt;
            if v.phases[0] >= 1.0 {
                v.phases[0] -= 1.0;
            }
            return (s, s);
        }

        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;
        let base_dt = base_hz * inv_sr;
        for (i, phase) in v.phases.iter_mut().enumerate().take(u_count) {
            let dt = (base_dt * prep.det_mult[i]).clamp(1e-6, 0.48);
            let s = bank.sample(*phase, dt, frame_pos);
            *phase += dt;
            if *phase >= 1.0 {
                *phase -= 1.0;
            }
            acc_l += s * prep.pan_l[i];
            acc_r += s * prep.pan_r[i];
        }
        (acc_l * prep.norm, acc_r * prep.norm)
    }

    #[inline]
    fn render_va_voice(
        v: &mut Voice,
        va: &VirtualAnalogSpec,
        prep: &PreparedVaBlock,
        base_hz: f32,
        voice_drift_mult: f32,
        inv_sr: f32,
        lfo_sig: f32,
    ) -> (f32, f32) {
        let u_count = prep.u_count;
        let drifted_dt = base_hz * voice_drift_mult * inv_sr;
        let pw = (va.osc1_pulse_width + va.pwm_depth * lfo_sig).clamp(0.06, 0.94);
        let saw_pulse = va.osc1_saw_pulse.clamp(0.0, 1.0);
        let osc2_active = va.osc2_level > 1e-4;

        let mut acc_l = 0.0f32;
        let mut acc_r = 0.0f32;

        for i in 0..u_count {
            let dt1 = (drifted_dt * prep.det_mult[i]).clamp(1e-6, 0.46);
            let p1 = v.phases[i];

            // Bandlimited Saw
            let mut saw1 = 2.0 * p1 - 1.0;
            saw1 -= poly_blep(p1, dt1);

            // Bandlimited Pulse
            let mut pulse1 = if p1 < pw { 1.0 } else { -1.0 };
            pulse1 += poly_blep(p1, dt1);
            let p1_pw = {
                let x = p1 - pw;
                if x < 0.0 {
                    x + 1.0
                } else {
                    x
                }
            };
            pulse1 -= poly_blep(p1_pw, dt1);

            v.phases[i] += dt1;
            if v.phases[i] >= 1.0 {
                v.phases[i] -= 1.0;
            }

            let mut s = saw1 * (1.0 - saw_pulse) + pulse1 * saw_pulse;

            if osc2_active {
                let dt2 = (drifted_dt * prep.det_mult[i] * prep.osc2_ratio).clamp(1e-6, 0.46);
                let p2 = v.osc2_phases[i];
                let mut saw2 = 2.0 * p2 - 1.0 - poly_blep(p2, dt2);
                if va.osc2_shape > 0.01 {
                    let mut sq2 = if p2 < 0.5 { 1.0 } else { -1.0 };
                    sq2 += poly_blep(p2, dt2);
                    sq2 -= poly_blep(
                        {
                            let x = p2 + 0.5;
                            if x >= 1.0 {
                                x - 1.0
                            } else {
                                x
                            }
                        },
                        dt2,
                    );
                    let m = va.osc2_shape.clamp(0.0, 1.0);
                    saw2 = saw2 * (1.0 - m) + sq2 * m;
                } else if va.osc2_shape < -0.01 {
                    let tri2 = 1.0 - 4.0 * (p2 - 0.5).abs();
                    let m = (-va.osc2_shape).clamp(0.0, 1.0);
                    saw2 = saw2 * (1.0 - m) + tri2 * m;
                }
                v.osc2_phases[i] += dt2;
                if v.osc2_phases[i] >= 1.0 {
                    v.osc2_phases[i] -= 1.0;
                }
                s = (s + saw2 * va.osc2_level) * prep.osc2_norm;
            }

            acc_l += s * prep.pan_l[i];
            acc_r += s * prep.pan_r[i];
        }

        if va.sub_level > 1e-4 {
            let sub_dt = (drifted_dt * 0.5).clamp(1e-6, 0.46);
            let sub_s = fast_sin_f32(v.sub_phase * TAU) * va.sub_level;
            v.sub_phase += sub_dt;
            if v.sub_phase >= 1.0 {
                v.sub_phase -= 1.0;
            }
            acc_l += sub_s * 0.7;
            acc_r += sub_s * 0.7;
        }

        (acc_l * prep.norm, acc_r * prep.norm)
    }

    #[inline]
    fn render_fm_voice(
        v: &mut Voice,
        fm: &FmGroupSpec,
        fm_preps: &[PreparedAdsr; 4],
        base_hz: f32,
        inv_sr: f32,
    ) -> (f32, f32) {
        let mut op_out = [0.0f32; 4];

        for i in 0..4 {
            let op = &fm.ops[i];
            let env_val = v.fm_envs[i].tick_prepared(&fm_preps[i]);
            let vel_scale = (1.0 - op.vel_sens) + op.vel_sens * v.velocity;
            let amp = op.level * env_val * vel_scale;

            // Phase modulation sum from preceding operators
            let pm = match i {
                0 => fm.feedback_op0 * v.fm_op0_prev,
                1 => fm.routing_weights[0] * op_out[0],
                2 => fm.routing_weights[1] * op_out[1] + fm.routing_weights[3] * op_out[0],
                3 => {
                    fm.routing_weights[2] * op_out[2]
                        + fm.routing_weights[4] * op_out[1]
                        + fm.routing_weights[5] * op_out[0]
                }
                _ => 0.0,
            };

            let hz = (base_hz * op.ratio + op.detune_hz).max(0.1);
            // Anti-alias FM operators whose base frequency exceeds Nyquist
            if hz * inv_sr < 0.47 {
                let raw = fast_sin_f32(v.fm_phases[i] * TAU + pm);
                if i == 0 {
                    v.fm_op0_prev = 0.5 * (v.fm_op0_prev + raw);
                }
                op_out[i] = raw * amp;
                v.fm_phases[i] += hz * inv_sr;
                if v.fm_phases[i] >= 1.0 {
                    v.fm_phases[i] -= (v.fm_phases[i] as u32) as f32;
                }
            }
        }

        let mut carrier_sum = 0.0f32;
        let mut weight_sum = 0.0f32;
        for i in 0..4 {
            let cm = fm.ops[i].carrier_mix;
            if cm > 1e-4 {
                carrier_sum += op_out[i] * cm;
                weight_sum += cm;
            }
        }
        let s = if weight_sum > 1e-4 {
            fast_tanh(carrier_sum / weight_sum.max(1.0))
        } else {
            0.0
        };
        (s, s)
    }
}

struct PreparedWtBlock {
    u_count: usize,
    norm: f32,
    det_mult: [f32; MAX_UNISON],
    pan_l: [f32; MAX_UNISON],
    pan_r: [f32; MAX_UNISON],
}

impl PreparedWtBlock {
    #[inline]
    fn new(wt: &WavetableSpec) -> Self {
        let u_count = (wt.unison_voices.clamp(1, MAX_UNISON as u8)) as usize;
        let norm = 1.0 / sqrt_f32(u_count as f32);
        let center = (u_count - 1) as f32 * 0.5;
        let spread = wt.stereo_spread.clamp(0.0, 1.0);
        let mut det_mult = [1.0f32; MAX_UNISON];
        let mut pan_l = [0.707_106_77_f32; MAX_UNISON];
        let mut pan_r = [0.707_106_77_f32; MAX_UNISON];
        if u_count > 1 {
            for i in 0..u_count {
                let pos = ((i as f32) - center) / center.max(1.0);
                let detune_semi = pos * (wt.unison_detune_cents * 0.01);
                det_mult[i] = exp2_f32(detune_semi * (1.0 / 12.0));
                let pan = 0.5 + 0.5 * pos * spread;
                pan_l[i] = sqrt_f32(1.0 - pan);
                pan_r[i] = sqrt_f32(pan);
            }
        }
        Self {
            u_count,
            norm,
            det_mult,
            pan_l,
            pan_r,
        }
    }
}

struct PreparedVaBlock {
    u_count: usize,
    norm: f32,
    osc2_ratio: f32,
    osc2_norm: f32,
    det_mult: [f32; 4],
    pan_l: [f32; 4],
    pan_r: [f32; 4],
}

impl PreparedVaBlock {
    #[inline]
    fn new(va: &VirtualAnalogSpec) -> Self {
        let u_count = (va.unison_voices.clamp(1, 4)) as usize;
        let norm = 1.0 / sqrt_f32(u_count as f32);
        let center = (u_count - 1) as f32 * 0.5;
        let spread = va.stereo_spread.clamp(0.0, 1.0);
        let osc2_ratio = exp2_f32((va.osc2_semitones + va.osc2_detune_cents * 0.01) * (1.0 / 12.0));
        let osc2_norm = 1.0 / (1.0 + 0.5 * va.osc2_level);
        let mut det_mult = [1.0f32; 4];
        let mut pan_l = [0.707_106_77_f32; 4];
        let mut pan_r = [0.707_106_77_f32; 4];
        for i in 0..u_count {
            let pos = if u_count > 1 {
                ((i as f32) - center) / center.max(1.0)
            } else {
                0.0
            };
            det_mult[i] = exp2_f32((pos * va.unison_detune_cents * 0.01) * (1.0 / 12.0));
            let pan = 0.5 + 0.5 * pos * spread;
            pan_l[i] = sqrt_f32(1.0 - pan);
            pan_r[i] = sqrt_f32(pan);
        }
        Self {
            u_count,
            norm,
            osc2_ratio,
            osc2_norm,
            det_mult,
            pan_l,
            pan_r,
        }
    }
}
