//! Core allocation-free DSP primitives for `simulacrum-core`.

use alloc::vec;
use alloc::vec::Vec;
use core::f32::consts::{FRAC_PI_2, PI, TAU};

use crate::math::{
    ceil_f32, cos_f64, exp_f32, fast_sin_f32, fast_tan_pos_f32, floor_f32, ln_1p_f32, log2_f32,
    powf_f32, powf_f64, sin_f32, sin_f64, sqrt_f32, sqrt_f64,
};
use crate::patch::{
    AdsrSpec, FilterSpec, FilterTopology, HarmonicFrame, MasterFxSpec, WaveshaperSpec,
    WAVESHAPER_POINTS,
};

/// Lowest supported synthesizer sample rate in Hz (lo-fi / retro / embedded telephony floor).
pub const MIN_SAMPLE_RATE: f32 = 4_000.0;
/// Highest supported synthesizer sample rate in Hz (covers 8x/16x oversampled, DXD 352.8 kHz, 384 kHz, and 768 kHz).
pub const MAX_SAMPLE_RATE: f32 = 768_000.0;

/// Clamps `sample_rate` into `[MIN_SAMPLE_RATE, MAX_SAMPLE_RATE]`, falling back to `48_000.0` if non-finite.
#[inline]
pub fn clamp_sample_rate(sample_rate: f32) -> f32 {
    if sample_rate.is_finite() {
        sample_rate.clamp(MIN_SAMPLE_RATE, MAX_SAMPLE_RATE)
    } else {
        48_000.0
    }
}

#[inline]
fn flush_denormal_f32(x: f32) -> f32 {
    if x.abs() < 1e-24 {
        0.0
    } else {
        x
    }
}

#[inline]
fn flush_denormal_f64(x: f64) -> f64 {
    if x.abs() < 1e-24 {
        0.0
    } else {
        x
    }
}

/// Fast rational `tanh` approximation smooth across `(-inf, +inf)`.
#[inline]
pub fn fast_tanh(x: f32) -> f32 {
    let xc = x.clamp(-4.5, 4.5);
    let x2 = xc * xc;
    xc * (27.0 + x2) / (27.0 + 9.0 * x2)
}

/// Converts MIDI note number (`69.0` = A4 = `440.0` Hz) to frequency in Hz.
#[inline]
pub fn midi_to_hz(note: f32) -> f32 {
    midi_to_hz_at(note, 440.0)
}

/// Converts fractional semitone position (`69.0` = A4) to frequency in Hz using `a4_hz` concert pitch.
#[inline]
pub fn midi_to_hz_at(note: f32, a4_hz: f32) -> f32 {
    a4_hz * powf_f32(2.0, (note - 69.0) * (1.0 / 12.0))
}

/// 128-note microtonal tuning table (mapping MIDI key `0..128` to fractional semitones relative to key `69 = a4_hz`).
///
/// Compatible with Scala (`.scl`), MTS-ESP, and Runepact `HarmonicMap` microtonal layouts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuningTable {
    pub a4_hz: f32,
    pub semitones: [f32; 128],
}

impl Default for TuningTable {
    fn default() -> Self {
        Self::equal_temperament(440.0)
    }
}

impl TuningTable {
    /// Standard 12-TET equal temperament anchored at `a4_hz` (e.g. `440.0`, `442.0`, `432.0` Hz).
    #[must_use]
    pub fn equal_temperament(a4_hz: f32) -> Self {
        let a4 = if a4_hz.is_finite() {
            a4_hz.clamp(100.0, 1_760.0)
        } else {
            440.0
        };
        let mut semitones = [0.0f32; 128];
        let mut k = 0usize;
        while k < 128 {
            semitones[k] = k as f32;
            k += 1;
        }
        Self {
            a4_hz: a4,
            semitones,
        }
    }

    /// Builds a repeating octave scale from `degree_cents` (where `0.0` is `root_key`, repeating every `period_cents`, e.g. `1200.0`).
    #[must_use]
    pub fn from_scale_cents(
        a4_hz: f32,
        root_key: u8,
        degree_cents: &[f32],
        period_cents: f32,
    ) -> Self {
        if degree_cents.is_empty() || !period_cents.is_finite() || period_cents <= 0.0 {
            return Self::equal_temperament(a4_hz);
        }
        let mut table = Self::equal_temperament(a4_hz);
        let n_deg = degree_cents.len() as i32;
        let root = i32::from(root_key.min(127));
        let period_semi = period_cents * 0.01;
        for k in 0..128i32 {
            let rel = k - root;
            let oct = rel.div_euclid(n_deg) as f32;
            let deg = rel.rem_euclid(n_deg) as usize;
            table.semitones[k as usize] =
                (root as f32) + oct * period_semi + degree_cents[deg] * 0.01;
        }
        table
    }
}

/// Deterministic xorshift32 PRNG for repeatable noise & analog voice drift.
#[derive(Debug, Clone, Copy)]
pub struct Rng32(u32);

impl Rng32 {
    pub const fn new(seed: u32) -> Self {
        // Avalanche small integer seeds via Murmur3/SplitMix32 mixer so seeds 1, 2, 3 decorrelate immediately.
        let mut z = if seed == 0 {
            0x9E37_79B9
        } else {
            seed.wrapping_add(0x9E37_79B9)
        };
        z = (z ^ (z >> 16)).wrapping_mul(0x85EB_CA6B);
        z = (z ^ (z >> 13)).wrapping_mul(0xC2B2_AE35);
        z ^= z >> 16;
        Self(if z == 0 { 0x9E37_79B9 } else { z })
    }

    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        ((x >> 8) as f32) * (2.0 / 16_777_216.0) - 1.0
    }
}

/// PolyBLEP residual for bandlimiting virtual-analog saw and pulse discontinuities.
#[inline]
pub fn poly_blep(t: f32, dt: f32) -> f32 {
    if dt <= 1e-7 {
        return 0.0;
    }
    if t < dt {
        let u = t / dt;
        u + u - u * u - 1.0
    } else if t > 1.0 - dt {
        let u = (t - 1.0) / dt;
        u * u + u + u + 1.0
    } else {
        0.0
    }
}

/// Pre-rendered mip-mapped 2D wavetable bank (up to 8 morph frames × 9 octave mip levels × 1024 samples).
/// Pre-built once when a `PatchSpec` is loaded—zero allocations during realtime playback.
pub const WT_LEN: usize = 1024;
pub const WT_MASK: usize = WT_LEN - 1;
pub const MAX_MIP_LEVELS: usize = 9;
pub const MAX_WT_FRAMES: usize = 8;

#[derive(Clone)]
pub struct MipWavetableBank {
    pub frame_count: usize,
    /// `[frame][mip][sample]`
    pub tables: Vec<[[f32; WT_LEN]; MAX_MIP_LEVELS]>,
}

impl Default for MipWavetableBank {
    fn default() -> Self {
        Self::from_frames(&[HarmonicFrame {
            magnitudes: vec![1.0, 0.5, 0.333, 0.25, 0.2, 0.166, 0.142, 0.125],
            phases: Vec::new(),
        }])
    }
}

impl MipWavetableBank {
    /// Synthesizes Nyquist-safe octave mip-maps from harmonic partial definitions.
    pub fn from_frames(frames: &[HarmonicFrame]) -> Self {
        let count = frames.len().clamp(1, MAX_WT_FRAMES);
        let mut tables = vec![[[0.0f32; WT_LEN]; MAX_MIP_LEVELS]; count];
        // Mip max harmonics: mip 0 -> 128, mip 1 -> 64, ..., mip 7 -> 1, mip 8 -> 1
        let mip_max_harm: [usize; MAX_MIP_LEVELS] = [128, 64, 32, 16, 8, 4, 2, 1, 1];

        for (fi, frame) in frames.iter().take(count).enumerate() {
            // Compute full-bandwidth normalization scale from mip 0 so all mip levels preserve perceived gain.
            let mut peak = 0.0f32;
            for (mip, mip_table) in tables[fi].iter_mut().enumerate().take(MAX_MIP_LEVELS) {
                let max_h = mip_max_harm[mip].min(frame.magnitudes.len());
                for (s, cell) in mip_table.iter_mut().enumerate().take(WT_LEN) {
                    let base_theta = (s as f32) * (TAU / WT_LEN as f32);
                    let mut acc = 0.0f32;
                    for h_idx in 0..max_h {
                        let mag = frame.magnitudes[h_idx];
                        if mag.abs() < 1e-6 {
                            continue;
                        }
                        let h = (h_idx + 1) as f32;
                        let ph = frame.phases.get(h_idx).copied().unwrap_or(0.0);
                        acc += mag * sin_f32(h * base_theta + ph);
                    }
                    *cell = acc;
                    if mip == 0 && acc.abs() > peak {
                        peak = acc.abs();
                    }
                }
            }
            let norm = if peak > 1e-5 { 1.0 / peak } else { 1.0 };
            for mip_table in tables[fi].iter_mut().take(MAX_MIP_LEVELS) {
                for cell in mip_table.iter_mut().take(WT_LEN) {
                    *cell *= norm;
                }
            }
        }
        Self {
            frame_count: count,
            tables,
        }
    }

    /// Samples the 2D wavetable with linear sample interpolation and smooth frame morphing.
    #[inline]
    pub fn sample(&self, phase: f32, phase_inc: f32, frame_pos: f32) -> f32 {
        // Choose mip level so highest harmonic stays safely below 0.45 * sample_rate.
        // At mip 0 (128 harmonics), safe when phase_inc <= 0.45 / 128 ~= 0.003515.
        let ratio = (phase_inc * (128.0 / 0.45)).max(1.0);
        let mip = (ceil_f32(log2_f32(ratio)) as usize).min(MAX_MIP_LEVELS - 1);

        let p = (phase - floor_f32(phase)) * (WT_LEN as f32);
        let idx0 = (p as usize) & WT_MASK;
        let idx1 = (idx0 + 1) & WT_MASK;
        let frac = p - (p as usize as f32);

        if self.frame_count <= 1 {
            let t = &self.tables[0][mip];
            return t[idx0] + frac * (t[idx1] - t[idx0]);
        }

        let fp = frame_pos.clamp(0.0, 1.0) * ((self.frame_count - 1) as f32);
        let f0 = (fp as usize).min(self.frame_count - 1);
        let f1 = (f0 + 1).min(self.frame_count - 1);
        let f_frac = fp - (f0 as f32);

        let t0 = &self.tables[f0][mip];
        let s0 = t0[idx0] + frac * (t0[idx1] - t0[idx0]);
        if f0 == f1 || f_frac <= 1e-5 {
            return s0;
        }
        let t1 = &self.tables[f1][mip];
        let s1 = t1[idx0] + frac * (t1[idx1] - t1[idx0]);
        s0 + f_frac * (s1 - s0)
    }
}

/// Analog-style RC curved ADSR envelope generator.
#[derive(Debug, Clone, Copy)]
pub struct CurvedAdsr {
    stage: EnvStage,
    level: f32,
    sample_rate: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EnvStage {
    Idle,
    Attack,
    Decay,
    Sustain,
    Release,
}

impl CurvedAdsr {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            stage: EnvStage::Idle,
            level: 0.0,
            sample_rate: clamp_sample_rate(sample_rate),
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = clamp_sample_rate(sample_rate);
    }

    #[inline]
    pub fn trigger(&mut self, retrigger_from_zero: bool) {
        if retrigger_from_zero {
            self.level = 0.0;
        }
        self.stage = EnvStage::Attack;
    }

    #[inline]
    pub fn release(&mut self) {
        if self.stage != EnvStage::Idle {
            self.stage = EnvStage::Release;
        }
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.stage != EnvStage::Idle
    }

    #[inline]
    pub fn level(&self) -> f32 {
        self.level
    }
}

/// Block-rate precomputed coefficients for [`CurvedAdsr`].
#[derive(Debug, Clone, Copy)]
pub struct PreparedAdsr {
    pub atk_target: f32,
    pub atk_coeff: f32,
    pub dec_coeff: f32,
    pub sus: f32,
    pub sus_alpha: f32,
    pub rel_coeff: f32,
}

impl PreparedAdsr {
    #[inline]
    pub fn new(sample_rate: f32, spec: &AdsrSpec, rate_scale: f32) -> Self {
        let sr = clamp_sample_rate(sample_rate);
        let curve = spec.curve.clamp(0.05, 1.0);
        let rs = rate_scale.max(0.25);
        let atk_samples = ((spec.attack_ms.max(0.4) * 0.001) * sr / rs).max(1.0);
        let dec_samples = ((spec.decay_ms.max(1.0) * 0.001) * sr / rs).max(1.0);
        let rel_samples = ((spec.release_ms.max(1.5) * 0.001) * sr / rs).max(1.0);
        let dec_tc = 1.5 + (1.0 - curve) * 3.5;
        let rel_tc = 1.8 + (1.0 - curve) * 3.2;
        let sus_alpha = if (sr - 48_000.0).abs() < 0.5 {
            0.01
        } else {
            1.0 - powf_f32(0.99, 48_000.0 / sr)
        };
        Self {
            atk_target: 1.0 + curve * 0.35,
            atk_coeff: 1.0 - exp_f32(-2.2 / atk_samples),
            dec_coeff: 1.0 - exp_f32(-dec_tc / dec_samples),
            sus: spec.sustain.clamp(0.0, 1.0),
            sus_alpha,
            rel_coeff: 1.0 - exp_f32(-rel_tc / rel_samples),
        }
    }
}

/// Block-rate precomputed coefficients for [`NonlinearWaveshaper`].
#[derive(Debug, Clone, Copy)]
pub struct PreparedWaveshaper {
    pub active: bool,
    pub mix: f32,
    pub one_minus_mix: f32,
    pub hp_r: f32,
    pub drive: f32,
    pub bias: f32,
    pub bias_offset: f32,
    pub lp_g: f32,
    pub dc_r: f32,
    pub norm: f32,
    pub curve: [f32; WAVESHAPER_POINTS],
}

impl PreparedWaveshaper {
    #[inline]
    pub fn new(sample_rate: f32, spec: &WaveshaperSpec) -> Self {
        let sr = clamp_sample_rate(sample_rate);
        let mix = spec.mix.clamp(0.0, 1.0);
        if mix <= 1e-4 {
            return Self {
                active: false,
                mix,
                one_minus_mix: 1.0 - mix,
                hp_r: 0.0,
                drive: 1.0,
                bias: 0.0,
                bias_offset: 0.0,
                lp_g: 0.0,
                dc_r: 0.0,
                norm: 1.0,
                curve: spec.curve,
            };
        }
        let hp_fc = spec.pre_hpf_hz.clamp(8.0, 450.0);
        let drive = spec.pre_gain.clamp(0.25, 64.0);
        let bias = spec.bias.clamp(-0.9, 0.9);
        let os_sr = sr * 2.0;
        let lp_fc = spec.post_lpf_hz.clamp(800.0, sr * 0.46);
        Self {
            active: true,
            mix,
            one_minus_mix: 1.0 - mix,
            hp_r: exp_f32(-TAU * hp_fc / sr),
            drive,
            bias,
            bias_offset: eval_waveshaper_curve(bias, &spec.curve),
            lp_g: 1.0 - exp_f32(-TAU * lp_fc / os_sr),
            dc_r: exp_f32(-TAU * 20.0 / sr),
            norm: 1.0 / (1.0 + 0.15 * ln_1p_f32((drive - 1.0).max(0.0))),
            curve: spec.curve,
        }
    }
}

/// Block-rate precomputed coefficients for [`VoiceFilter`].
#[derive(Debug, Clone, Copy)]
pub struct PreparedFilter {
    pub topology: FilterTopology,
    pub nyq: f32,
    pub ladder_nyq: f32,
    pub res: f32,
    pub k: f32,
    pub drive: f32,
    pub inv_sqrt_drive: f32,
    pub svf_morph: f32,
    pub fb_hp_alpha: f32,
    pub comp: f32,
    pub diode_mode: bool,
}

impl PreparedFilter {
    #[inline]
    pub fn new(sample_rate: f32, spec: &FilterSpec) -> Self {
        let sr = clamp_sample_rate(sample_rate);
        let res = spec.resonance.clamp(0.0, 0.985);
        let os_rate = sr * 2.0;
        let (k, drive, diode_mode, comp) = match spec.topology {
            FilterTopology::ZdfSvf2Pole => {
                (2.0 - 1.96 * res, spec.drive.clamp(0.5, 6.0), false, 1.0)
            }
            FilterTopology::ZdfLadder4Pole => (
                res * 4.05,
                spec.drive.clamp(0.5, 10.0),
                false,
                1.0 + 0.25 * res,
            ),
            FilterTopology::AcidDiodeLadder => (
                powf_f32(res, 0.82) * 4.45,
                spec.drive.clamp(0.5, 10.0),
                true,
                1.0 + 0.45 * res,
            ),
            FilterTopology::Bypass => (0.0, 1.0, false, 1.0),
        };
        Self {
            topology: spec.topology,
            nyq: sr * 0.46,
            ladder_nyq: sr * 0.45,
            res,
            k,
            drive,
            inv_sqrt_drive: 1.0 / sqrt_f32(drive),
            svf_morph: spec.svf_morph.clamp(0.0, 1.0),
            fb_hp_alpha: 1.0 - exp_f32(-TAU * 135.0 / os_rate),
            comp,
            diode_mode,
        }
    }
}

/// Block-rate precomputed coefficients for [`MasterBus`].
#[derive(Debug, Clone, Copy)]
pub struct PreparedMasterFx {
    pub fx: MasterFxSpec,
    pub drive_dc_alpha: f32,
    pub reverb_damp: f32,
}

impl PreparedMasterFx {
    #[inline]
    pub fn new(sample_rate: f32, fx: &MasterFxSpec) -> Self {
        let sr = clamp_sample_rate(sample_rate);
        let is_48k = (sr - 48_000.0).abs() < 0.5;
        let drive_dc_alpha = if is_48k {
            0.002
        } else {
            1.0 - powf_f32(0.998, 48_000.0 / sr)
        };
        let raw_damp = fx.reverb_damping.clamp(0.05, 0.92);
        let reverb_damp = if is_48k {
            raw_damp
        } else {
            powf_f32(raw_damp, 48_000.0 / sr)
        };
        Self {
            fx: *fx,
            drive_dc_alpha,
            reverb_damp,
        }
    }
}

impl CurvedAdsr {
    #[inline]
    pub fn tick_prepared(&mut self, prep: &PreparedAdsr) -> f32 {
        match self.stage {
            EnvStage::Idle => 0.0,
            EnvStage::Attack => {
                self.level += (prep.atk_target - self.level) * prep.atk_coeff;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = EnvStage::Decay;
                }
                self.level
            }
            EnvStage::Decay => {
                self.level += (prep.sus - self.level) * prep.dec_coeff;
                if (self.level - prep.sus).abs() < 1e-4 {
                    self.level = prep.sus;
                    self.stage = EnvStage::Sustain;
                }
                self.level
            }
            EnvStage::Sustain => {
                self.level += (prep.sus - self.level) * prep.sus_alpha;
                self.level
            }
            EnvStage::Release => {
                self.level -= self.level * prep.rel_coeff;
                if self.level < 1e-4 {
                    self.level = 0.0;
                    self.stage = EnvStage::Idle;
                }
                self.level
            }
        }
    }

    #[inline]
    pub fn tick(&mut self, spec: &AdsrSpec, rate_scale: f32) -> f32 {
        let prep = PreparedAdsr::new(self.sample_rate, spec, rate_scale);
        self.tick_prepared(&prep)
    }
}

/// Evaluates a 17-knot `WaveshaperSpec` transfer curve over `(-inf, +inf)` using smooth rational
/// domain compression `s = x / (1 + |x|) in (-1, +1)` and Hermite-smoothed interpolation.
#[inline]
pub fn eval_waveshaper_curve(x: f32, curve: &[f32; WAVESHAPER_POINTS]) -> f32 {
    let s = x / (1.0 + x.abs());
    let pos = ((s * 0.5 + 0.5) * ((WAVESHAPER_POINTS - 1) as f32))
        .clamp(0.0, (WAVESHAPER_POINTS - 1) as f32);
    let idx = (pos as usize).min(WAVESHAPER_POINTS - 2);
    let frac = pos - (idx as f32);

    let y0 = curve[idx.saturating_sub(1)];
    let y1 = curve[idx];
    let y2 = curve[idx + 1];
    let y3 = curve[(idx + 2).min(WAVESHAPER_POINTS - 1)];

    // Catmull-Rom cubic spline interpolation across the 4 neighboring knots
    let c0 = y1;
    let c1 = 0.5 * (y2 - y0);
    let c2 = y0 - 2.5 * y1 + 2.0 * y2 - 0.5 * y3;
    let c3 = 0.5 * (y3 - y0) + 1.5 * (y1 - y2);
    ((c3 * frac + c2) * frac + c1) * frac + c0
}

/// Allocation-free 2x-oversampled nonlinear waveshaper stage with pre-HPF, DC bias cancellation, and post-LPF.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NonlinearWaveshaper {
    sample_rate: f32,
    pre_hp_x: f32,
    pre_hp_y: f32,
    prev_in: f32,
    post_lp: f32,
    dc_x: f32,
    dc_y: f32,
}

impl NonlinearWaveshaper {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate: clamp_sample_rate(sample_rate),
            pre_hp_x: 0.0,
            pre_hp_y: 0.0,
            prev_in: 0.0,
            post_lp: 0.0,
            dc_x: 0.0,
            dc_y: 0.0,
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = clamp_sample_rate(sample_rate);
    }

    pub fn reset(&mut self) {
        self.pre_hp_x = 0.0;
        self.pre_hp_y = 0.0;
        self.prev_in = 0.0;
        self.post_lp = 0.0;
        self.dc_x = 0.0;
        self.dc_y = 0.0;
    }

    #[inline]
    pub fn process_prepared(&mut self, input: f32, p: &PreparedWaveshaper) -> f32 {
        if !p.active {
            self.prev_in = input;
            return input;
        }

        let hp_out = p.hp_r * (self.pre_hp_y + input - self.pre_hp_x);
        self.pre_hp_x = input;
        self.pre_hp_y = hp_out;

        let mid_x = 0.5 * (self.prev_in + hp_out);
        self.prev_in = hp_out;

        let y_mid = eval_waveshaper_curve(mid_x * p.drive + p.bias, &p.curve) - p.bias_offset;
        self.post_lp += p.lp_g * (y_mid - self.post_lp);

        let y_cur = eval_waveshaper_curve(hp_out * p.drive + p.bias, &p.curve) - p.bias_offset;
        self.post_lp += p.lp_g * (y_cur - self.post_lp);

        let wet = flush_denormal_f32(p.dc_r * (self.dc_y + self.post_lp - self.dc_x));
        self.pre_hp_y = flush_denormal_f32(self.pre_hp_y);
        self.post_lp = flush_denormal_f32(self.post_lp);
        self.dc_x = self.post_lp;
        self.dc_y = wet;

        input * p.one_minus_mix + (wet * p.norm) * p.mix
    }

    /// Processes a stereo pair, as two separate shapers would: one of them is worked out when both are in the same
    /// state and get the same input.
    #[inline]
    pub fn process_stereo_prepared(
        sl: &mut NonlinearWaveshaper,
        sr: &mut NonlinearWaveshaper,
        in_l: f32,
        in_r: f32,
        p: &PreparedWaveshaper,
    ) -> (f32, f32) {
        let twins = in_l == in_r && *sl == *sr;
        let out_l = sl.process_prepared(in_l, p);
        if twins {
            *sr = *sl;
            return (out_l, out_l);
        }
        (out_l, sr.process_prepared(in_r, p))
    }

    #[inline]
    pub fn process(&mut self, input: f32, spec: &WaveshaperSpec) -> f32 {
        let p = PreparedWaveshaper::new(self.sample_rate, spec);
        self.process_prepared(input, &p)
    }
}

/// Zero-Delay Feedback nonlinear per-voice filter (2-pole Cytomic SVF, 4-pole Ladder, and 303 Diode Ladder).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceFilter {
    s1: f32,
    s2: f32,
    s3: f32,
    s4: f32,
    fb_lp: f32,
    sample_rate: f32,
}

impl VoiceFilter {
    pub fn new(sample_rate: f32) -> Self {
        Self {
            s1: 0.0,
            s2: 0.0,
            s3: 0.0,
            s4: 0.0,
            fb_lp: 0.0,
            sample_rate: clamp_sample_rate(sample_rate),
        }
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32) {
        self.sample_rate = clamp_sample_rate(sample_rate);
    }

    pub fn reset(&mut self) {
        self.s1 = 0.0;
        self.s2 = 0.0;
        self.s3 = 0.0;
        self.s4 = 0.0;
        self.fb_lp = 0.0;
    }

    #[inline]
    pub fn process(&mut self, input: f32, cutoff_hz: f32, spec: &FilterSpec) -> f32 {
        let p = PreparedFilter::new(self.sample_rate, spec);
        self.process_prepared(input, cutoff_hz, &p)
    }

    #[inline]
    pub fn process_prepared(&mut self, input: f32, cutoff_hz: f32, p: &PreparedFilter) -> f32 {
        match p.topology {
            FilterTopology::Bypass => input,
            FilterTopology::ZdfSvf2Pole => {
                let fc = cutoff_hz.clamp(20.0, p.nyq);
                let g = fast_tan_pos_f32(PI * fc / self.sample_rate);
                let a1 = 1.0 / (1.0 + g * (g + p.k));
                let a2 = g * a1;
                let a3 = g * a2;
                Self::tick_svf_coeffs([self], [input], a1, a2, a3, p)[0]
            }
            FilterTopology::ZdfLadder4Pole | FilterTopology::AcidDiodeLadder => {
                let fc = cutoff_hz.clamp(20.0, p.ladder_nyq);
                let g = fast_tan_pos_f32(PI * fc / (self.sample_rate * 2.0));
                let gg = g / (1.0 + g);
                let g2 = gg * gg;
                let g3 = g2 * gg;
                let g4 = g3 * gg;
                let inv_den = 1.0 / (1.0 + p.k * g4);
                Self::tick_ladder_coeffs([self], [input], gg, g2, g3, inv_den, p)[0]
            }
        }
    }

    /// Processes a stereo pair sharing one pre-warped `tan_f32` cutoff evaluation per sample.
    /// The result is that of two separate filters. Two that are in the same state and get the same input (a mono
    /// voice) give the same output, so one of them is worked out and the other follows it.
    #[inline]
    pub fn process_stereo_prepared(
        fl: &mut VoiceFilter,
        fr: &mut VoiceFilter,
        in_l: f32,
        in_r: f32,
        cutoff_hz: f32,
        p: &PreparedFilter,
    ) -> (f32, f32) {
        let twins = in_l == in_r && *fl == *fr;
        match p.topology {
            FilterTopology::Bypass => (in_l, in_r),
            FilterTopology::ZdfSvf2Pole => {
                let fc = cutoff_hz.clamp(20.0, p.nyq);
                let g = fast_tan_pos_f32(PI * fc / fl.sample_rate);
                let a1 = 1.0 / (1.0 + g * (g + p.k));
                let a2 = g * a1;
                let a3 = g * a2;
                if twins {
                    let [out] = Self::tick_svf_coeffs([fl], [in_l], a1, a2, a3, p);
                    *fr = *fl;
                    return (out, out);
                }
                let [out_l, out_r] = Self::tick_svf_coeffs([fl, fr], [in_l, in_r], a1, a2, a3, p);
                (out_l, out_r)
            }
            FilterTopology::ZdfLadder4Pole | FilterTopology::AcidDiodeLadder => {
                let fc = cutoff_hz.clamp(20.0, p.ladder_nyq);
                let g = fast_tan_pos_f32(PI * fc / (fl.sample_rate * 2.0));
                let gg = g / (1.0 + g);
                let g2 = gg * gg;
                let g3 = g2 * gg;
                let g4 = g3 * gg;
                let inv_den = 1.0 / (1.0 + p.k * g4);
                if twins {
                    let [out] = Self::tick_ladder_coeffs([fl], [in_l], gg, g2, g3, inv_den, p);
                    *fr = *fl;
                    return (out, out);
                }
                let [out_l, out_r] =
                    Self::tick_ladder_coeffs([fl, fr], [in_l, in_r], gg, g2, g3, inv_den, p);
                (out_l, out_r)
            }
        }
    }

    /// The states of `N` filters side by side, one array a state.
    #[inline(always)]
    fn gather<const N: usize>(f: &[&mut VoiceFilter; N]) -> [[f32; N]; 5] {
        [
            lanes(|i| f[i].s1),
            lanes(|i| f[i].s2),
            lanes(|i| f[i].s3),
            lanes(|i| f[i].s4),
            lanes(|i| f[i].fb_lp),
        ]
    }

    /// One step of `N` two-pole filters with the same coefficients. Each gives what it would give alone, bit for bit.
    #[inline(always)]
    fn tick_svf_coeffs<const N: usize>(
        f: [&mut VoiceFilter; N],
        input: [f32; N],
        a1: f32,
        a2: f32,
        a3: f32,
        p: &PreparedFilter,
    ) -> [f32; N] {
        let [s1, s2, ..] = Self::gather(&f);
        let x: [f32; N] = lanes(|i| fast_tanh(input[i] * p.drive) * p.inv_sqrt_drive);
        let v3: [f32; N] = lanes(|i| x[i] - s2[i]);
        let v1: [f32; N] = lanes(|i| a1 * s1[i] + a2 * v3[i]);
        let v2: [f32; N] = lanes(|i| s2[i] + a2 * s1[i] + a3 * v3[i]);
        let n1: [f32; N] = lanes(|i| flush_denormal_f32(fast_tanh(2.0 * v1[i] - s1[i])));
        let n2: [f32; N] = lanes(|i| flush_denormal_f32(2.0 * v2[i] - s2[i]));
        for (i, f) in f.into_iter().enumerate() {
            f.s1 = n1[i];
            f.s2 = n2[i];
        }

        lanes(|i| {
            let (lp, bp, hp) = (v2[i], v1[i], x[i] - p.k * v1[i] - v2[i]);
            if p.svf_morph < 0.5 {
                let t = p.svf_morph * 2.0;
                lp * (1.0 - t) + bp * t
            } else {
                let t = (p.svf_morph - 0.5) * 2.0;
                bp * (1.0 - t) + hp * t
            }
        })
    }

    /// One step of `N` 2x-oversampled Zero-Delay-Feedback 4-pole nonlinear Ladder / Acid Diode filters with the same
    /// coefficients. Each gives what it would give alone, bit for bit.
    #[inline(always)]
    fn tick_ladder_coeffs<const N: usize>(
        f: [&mut VoiceFilter; N],
        input: [f32; N],
        gg: f32,
        g2: f32,
        g3: f32,
        inv_den: f32,
        p: &PreparedFilter,
    ) -> [f32; N] {
        let [mut s1, mut s2, mut s3, mut s4, mut fb_lp] = Self::gather(&f);
        let mut out = [0.0f32; N];
        let driven_in: [f32; N] = lanes(|i| fast_tanh(input[i] * p.drive));
        for _ in 0..2 {
            let s_est: [f32; N] = lanes(|i| g3 * s1[i] + g2 * s2[i] + gg * s3[i] + s4[i]);
            let u: [f32; N] = if p.diode_mode {
                fb_lp = lanes(|i| fb_lp[i] + p.fb_hp_alpha * (s_est[i] - fb_lp[i]));
                let fb: [f32; N] = lanes(|i| fast_tanh((s_est[i] - 0.65 * fb_lp[i]) * 1.35));
                lanes(|i| fast_tanh(((driven_in[i] - p.k * fb[i]) * inv_den) * 1.2))
            } else {
                lanes(|i| (driven_in[i] - p.k * s_est[i]) * inv_den)
            };

            let v1: [f32; N] = lanes(|i| (u[i] - s1[i]) * gg);
            let y1: [f32; N] = lanes(|i| v1[i] + s1[i]);
            let v2: [f32; N] = lanes(|i| (y1[i] - s2[i]) * gg);
            let y2: [f32; N] = lanes(|i| v2[i] + s2[i]);
            let v3: [f32; N] = lanes(|i| (y2[i] - s3[i]) * gg);
            let y3: [f32; N] = lanes(|i| v3[i] + s3[i]);
            let v4: [f32; N] = lanes(|i| (y3[i] - s4[i]) * gg);
            let y4: [f32; N] = lanes(|i| v4[i] + s4[i]);

            s1 = lanes(|i| flush_denormal_f32(fast_tanh(y1[i] + v1[i])));
            s2 = lanes(|i| flush_denormal_f32(y2[i] + v2[i]));
            s3 = lanes(|i| flush_denormal_f32(y3[i] + v3[i]));
            s4 = lanes(|i| flush_denormal_f32(fast_tanh(y4[i] + v4[i])));
            fb_lp = lanes(|i| flush_denormal_f32(fb_lp[i]));

            out = lanes(|i| y4[i] * p.comp);
        }
        for (i, f) in f.into_iter().enumerate() {
            (f.s1, f.s2, f.s3, f.s4, f.fb_lp) = (s1[i], s2[i], s3[i], s4[i], fb_lp[i]);
        }
        out
    }
}

/// One value for each of `N` filters.
#[inline(always)]
fn lanes<const N: usize>(f: impl FnMut(usize) -> f32) -> [f32; N] {
    core::array::from_fn(f)
}

/// Double-precision (`f64`) Biquad EQ section for fixed body resonances and shelves.
/// Uses `f64` coefficients and delay registers with subnormal zero-flushing so `< 60 Hz` shelves
/// remain free of pole quantization up to `768 kHz` and never stall x86 CPUs lacking FTZ/DAZ.
#[derive(Debug, Clone, Copy, Default)]
pub struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1_l: f64,
    z2_l: f64,
    z1_r: f64,
    z2_r: f64,
}

impl Biquad {
    pub fn set_low_shelf(&mut self, sr: f32, freq: f32, db: f32) {
        if db.abs() < 0.05 {
            self.set_identity();
            return;
        }
        let sr64 = f64::from(clamp_sample_rate(sr));
        let a = powf_f64(10.0, f64::from(db) / 40.0);
        let w0 = core::f64::consts::TAU * f64::from(freq).clamp(20.0, sr64 * 0.45) / sr64;
        let cos_w = cos_f64(w0);
        let alpha = sin_f64(w0) * 0.5 * core::f64::consts::SQRT_2;
        let two_sqrt_a_alpha = 2.0 * sqrt_f64(a) * alpha;

        let a0 = (a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha;
        self.b0 = (a * ((a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha)) / a0;
        self.b1 = (2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w)) / a0;
        self.b2 = (a * ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha)) / a0;
        self.a1 = (-2.0 * ((a - 1.0) + (a + 1.0) * cos_w)) / a0;
        self.a2 = ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0;
    }

    pub fn set_peaking(&mut self, sr: f32, freq: f32, q: f32, db: f32) {
        if db.abs() < 0.05 {
            self.set_identity();
            return;
        }
        let sr64 = f64::from(clamp_sample_rate(sr));
        let a = powf_f64(10.0, f64::from(db) / 40.0);
        let w0 = core::f64::consts::TAU * f64::from(freq).clamp(30.0, sr64 * 0.45) / sr64;
        let cos_w = cos_f64(w0);
        let alpha = sin_f64(w0) / (2.0 * f64::from(q).max(0.25));

        let a0 = 1.0 + alpha / a;
        self.b0 = (1.0 + alpha * a) / a0;
        self.b1 = (-2.0 * cos_w) / a0;
        self.b2 = (1.0 - alpha * a) / a0;
        self.a1 = (-2.0 * cos_w) / a0;
        self.a2 = (1.0 - alpha / a) / a0;
    }

    pub fn set_high_shelf(&mut self, sr: f32, freq: f32, db: f32) {
        if db.abs() < 0.05 {
            self.set_identity();
            return;
        }
        let sr64 = f64::from(clamp_sample_rate(sr));
        let a = powf_f64(10.0, f64::from(db) / 40.0);
        let w0 = core::f64::consts::TAU * f64::from(freq).clamp(200.0, sr64 * 0.45) / sr64;
        let cos_w = cos_f64(w0);
        let alpha = sin_f64(w0) * 0.5 * core::f64::consts::SQRT_2;
        let two_sqrt_a_alpha = 2.0 * sqrt_f64(a) * alpha;

        let a0 = (a + 1.0) - (a - 1.0) * cos_w + two_sqrt_a_alpha;
        self.b0 = (a * ((a + 1.0) + (a - 1.0) * cos_w + two_sqrt_a_alpha)) / a0;
        self.b1 = (-2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w)) / a0;
        self.b2 = (a * ((a + 1.0) + (a - 1.0) * cos_w - two_sqrt_a_alpha)) / a0;
        self.a1 = (2.0 * ((a - 1.0) - (a + 1.0) * cos_w)) / a0;
        self.a2 = ((a + 1.0) - (a - 1.0) * cos_w - two_sqrt_a_alpha) / a0;
    }

    fn set_identity(&mut self) {
        self.b0 = 1.0;
        self.b1 = 0.0;
        self.b2 = 0.0;
        self.a1 = 0.0;
        self.a2 = 0.0;
    }

    pub fn reset(&mut self) {
        self.z1_l = 0.0;
        self.z2_l = 0.0;
        self.z1_r = 0.0;
        self.z2_r = 0.0;
    }

    #[inline]
    pub fn tick_stereo(&mut self, l: f32, r: f32) -> (f32, f32) {
        let xl = f64::from(l);
        let xr = f64::from(r);
        let yl = self.b0 * xl + self.z1_l;
        self.z1_l = flush_denormal_f64(self.b1 * xl - self.a1 * yl + self.z2_l);
        self.z2_l = flush_denormal_f64(self.b2 * xl - self.a2 * yl);

        let yr = self.b0 * xr + self.z1_r;
        self.z1_r = flush_denormal_f64(self.b1 * xr - self.a1 * yr + self.z2_r);
        self.z2_r = flush_denormal_f64(self.b2 * xr - self.a2 * yr);
        (yl as f32, yr as f32)
    }
}

/// Pre-allocated stereo master bus processor (BodyEQ + Overdrive + BBD Chorus + Delay + 4-ch FDN Reverb).
pub struct MasterBus {
    sample_rate: f32,
    eq_low: Biquad,
    eq_mid: Biquad,
    eq_high: Biquad,
    drive_dc_l: f32,
    drive_dc_r: f32,

    chorus_buf_l: Vec<f32>,
    chorus_buf_r: Vec<f32>,
    chorus_idx: usize,
    chorus_phase: f64,

    delay_buf_l: Vec<f32>,
    delay_buf_r: Vec<f32>,
    delay_idx: usize,

    fdn_bufs: [Vec<f32>; 4],
    fdn_lens: [usize; 4],
    fdn_idx: [usize; 4],
    fdn_lp: [f32; 4],
}

impl MasterBus {
    pub fn new(sample_rate: f32) -> Self {
        let sr = clamp_sample_rate(sample_rate);
        let chorus_cap = ((0.060 * sr) as usize).next_power_of_two().max(2048);
        let delay_cap = ((1.20 * sr) as usize).max(4096);
        let scale = sr / 48_000.0;
        let fdn_lens = [
            ((1499.0 * scale) as usize).max(64),
            ((1877.0 * scale) as usize).max(64),
            ((2239.0 * scale) as usize).max(64),
            ((2683.0 * scale) as usize).max(64),
        ];

        let mut bus = Self {
            sample_rate: sr,
            eq_low: Biquad::default(),
            eq_mid: Biquad::default(),
            eq_high: Biquad::default(),
            drive_dc_l: 0.0,
            drive_dc_r: 0.0,
            chorus_buf_l: vec![0.0; chorus_cap],
            chorus_buf_r: vec![0.0; chorus_cap],
            chorus_idx: 0,
            chorus_phase: 0.0,
            delay_buf_l: vec![0.0; delay_cap],
            delay_buf_r: vec![0.0; delay_cap],
            delay_idx: 0,
            fdn_bufs: [
                vec![0.0; fdn_lens[0]],
                vec![0.0; fdn_lens[1]],
                vec![0.0; fdn_lens[2]],
                vec![0.0; fdn_lens[3]],
            ],
            fdn_lens,
            fdn_idx: [0; 4],
            fdn_lp: [0.0; 4],
        };
        bus.update_eq(&MasterFxSpec::default());
        bus
    }

    pub fn set_sample_rate(&mut self, sample_rate: f32, fx: &MasterFxSpec) {
        let sr = clamp_sample_rate(sample_rate);
        if (self.sample_rate - sr).abs() < 1e-3 {
            return;
        }
        *self = Self::new(sr);
        self.update_eq(fx);
    }

    pub fn update_eq(&mut self, fx: &MasterFxSpec) {
        self.eq_low
            .set_low_shelf(self.sample_rate, 160.0, fx.low_shelf_db);
        self.eq_mid
            .set_peaking(self.sample_rate, fx.mid_peak_hz, 1.1, fx.mid_peak_db);
        self.eq_high
            .set_high_shelf(self.sample_rate, 4200.0, fx.high_shelf_db);
    }

    pub fn reset(&mut self) {
        self.eq_low.reset();
        self.eq_mid.reset();
        self.eq_high.reset();
        self.drive_dc_l = 0.0;
        self.drive_dc_r = 0.0;
        self.chorus_buf_l.fill(0.0);
        self.chorus_buf_r.fill(0.0);
        self.delay_buf_l.fill(0.0);
        self.delay_buf_r.fill(0.0);
        for b in &mut self.fdn_bufs {
            b.fill(0.0);
        }
        self.fdn_lp = [0.0; 4];
    }

    #[inline]
    pub fn tick(&mut self, l: f32, r: f32, fx: &MasterFxSpec) -> (f32, f32) {
        let p = PreparedMasterFx::new(self.sample_rate, fx);
        self.tick_prepared(l, r, &p)
    }

    #[inline]
    pub fn tick_prepared(&mut self, mut l: f32, mut r: f32, p: &PreparedMasterFx) -> (f32, f32) {
        let fx = &p.fx;
        // 1. Asymmetric / Symmetric Overdrive
        if fx.drive_mix > 1e-3 {
            let drv = fx.drive_amount.clamp(1.0, 12.0);
            let asym = fx.drive_asymmetry.clamp(-0.6, 0.6);
            let wl = fast_tanh(l * drv + asym) - fast_tanh(asym);
            let wr = fast_tanh(r * drv + asym) - fast_tanh(asym);
            let dc_alpha = p.drive_dc_alpha;
            self.drive_dc_l =
                flush_denormal_f32(self.drive_dc_l + dc_alpha * (wl - self.drive_dc_l));
            self.drive_dc_r =
                flush_denormal_f32(self.drive_dc_r + dc_alpha * (wr - self.drive_dc_r));
            let dl = wl - self.drive_dc_l;
            let dr = wr - self.drive_dc_r;
            let m = fx.drive_mix.clamp(0.0, 1.0);
            l = l * (1.0 - m) + dl * m;
            r = r * (1.0 - m) + dr * m;
        }

        // 2. Fixed Body EQ
        (l, r) = self.eq_low.tick_stereo(l, r);
        (l, r) = self.eq_mid.tick_stereo(l, r);
        (l, r) = self.eq_high.tick_stereo(l, r);

        // 3. Stereo BBD Chorus
        if fx.chorus_mix > 1e-3 {
            let mask = self.chorus_buf_l.len() - 1;
            self.chorus_buf_l[self.chorus_idx] = l;
            self.chorus_buf_r[self.chorus_idx] = r;

            self.chorus_phase +=
                f64::from(fx.chorus_rate_hz.clamp(0.05, 6.0)) / f64::from(self.sample_rate);
            if self.chorus_phase >= 1.0 {
                self.chorus_phase -= 1.0;
            }
            let phase32 = self.chorus_phase as f32;
            let mod_l = fast_sin_f32(phase32 * TAU);
            let mod_r = fast_sin_f32(phase32 * TAU + FRAC_PI_2);
            let base_samps = 0.009 * self.sample_rate;
            let depth_samps = (fx.chorus_depth_ms.clamp(0.2, 12.0) * 0.001) * self.sample_rate;

            let read_interp = |buf: &[f32], write_idx: usize, delay: f32| -> f32 {
                let d = delay.clamp(1.0, (buf.len() - 3) as f32);
                let di = d as usize;
                let frac = d - (di as f32);
                let i0 = (write_idx + buf.len() - di) & mask;
                let i1 = (write_idx + buf.len() - di - 1) & mask;
                buf[i0] + frac * (buf[i1] - buf[i0])
            };

            let cl = read_interp(
                &self.chorus_buf_l,
                self.chorus_idx,
                base_samps + mod_l * depth_samps,
            );
            let cr = read_interp(
                &self.chorus_buf_r,
                self.chorus_idx,
                base_samps + mod_r * depth_samps,
            );
            self.chorus_idx = (self.chorus_idx + 1) & mask;

            let m = fx.chorus_mix.clamp(0.0, 1.0);
            l = l * (1.0 - 0.5 * m) + cl * (0.7 * m);
            r = r * (1.0 - 0.5 * m) + cr * (0.7 * m);
        }

        // 4. Stereo Ping-Pong Delay
        if fx.delay_mix > 1e-3 {
            let cap = self.delay_buf_l.len();
            let d_samps =
                ((fx.delay_time_ms.clamp(20.0, 1000.0) * 0.001) * self.sample_rate) as usize;
            let d_clamped = d_samps.clamp(1, cap - 1);
            let r_idx = (self.delay_idx + cap - d_clamped) % cap;
            let dl = self.delay_buf_l[r_idx];
            let dr = self.delay_buf_r[r_idx];
            let fb = fx.delay_feedback.clamp(0.0, 0.85);
            self.delay_buf_l[self.delay_idx] = l + dr * fb;
            self.delay_buf_r[self.delay_idx] = r + dl * fb;
            self.delay_idx = (self.delay_idx + 1) % cap;

            let m = fx.delay_mix.clamp(0.0, 1.0);
            l += dl * m;
            r += dr * m;
        }

        // 5. 4-Channel Householder FDN Reverb
        if fx.reverb_mix > 1e-3 {
            let mut outs = [0.0f32; 4];
            let damp = p.reverb_damp;
            for i in 0..4 {
                let raw = self.fdn_bufs[i][self.fdn_idx[i]];
                self.fdn_lp[i] = flush_denormal_f32(raw * (1.0 - damp) + self.fdn_lp[i] * damp);
                outs[i] = self.fdn_lp[i];
            }
            let sum = 0.5 * (outs[0] + outs[1] + outs[2] + outs[3]);
            let fb = (0.45 + 0.50 * fx.reverb_decay.clamp(0.0, 0.98)).min(0.96);
            let in_mono = (l + r) * 0.35;
            let signs = [1.0f32, -1.0, 1.0, -1.0];
            for i in 0..4 {
                let mixed = sum - outs[i];
                self.fdn_bufs[i][self.fdn_idx[i]] = in_mono * signs[i] + mixed * fb;
                self.fdn_idx[i] += 1;
                if self.fdn_idx[i] >= self.fdn_lens[i] {
                    self.fdn_idx[i] = 0;
                }
            }
            let rev_l = (outs[0] + outs[2]) * 0.5;
            let rev_r = (outs[1] + outs[3]) * 0.5;
            let m = fx.reverb_mix.clamp(0.0, 1.0);
            l = l * (1.0 - 0.35 * m) + rev_l * m;
            r = r * (1.0 - 0.35 * m) + rev_r * m;
        }

        // Safety soft limiter
        (fast_tanh(l), fast_tanh(r))
    }
}
