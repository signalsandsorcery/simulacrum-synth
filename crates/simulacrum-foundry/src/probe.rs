//! Active Diagnostic MIDI Probe Suite & Acoustic Forensics Extractor.
//!
//! Fires 6 structured MIDI probes at any `TargetOracle` to disentangle:
//! 1. Single-cycle harmonic wavetable evolution (Early / Mid / Sustain) across pitches
//! 2. Harmonicity vs. Inharmonic FM Sideband / Noise ratio
//! 3. Determinism vs. free-running phase / chorus modulation
//! 4. Monophonic Legato + Glide time vs. Polyphonic voice summing
//! 5. Velocity dynamics & TB-303 >100 Accent surge
//! 6. Amplitude & Brightness ADSR curves, stereo width, and post-voice reverb/delay tail

use std::f32::consts::TAU;

use serde::{Deserialize, Serialize};
use simulacrum_core::{dsp::midi_to_hz, AdsrSpec, HarmonicFrame, VoiceMode};

use crate::oracle::{MidiEvent, StereoBuffer, TargetOracle};

/// Quantitative acoustic forensics deduced by actively interrogating a target patch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProbeForensics {
    pub detected_voice_mode: VoiceMode,
    pub estimated_glide_ms: f32,
    /// Fraction of tonal energy falling on exact integer harmonics `1..=48` (`0.0..=1.0`).
    pub harmonicity_ratio: f32,
    /// Ratio of odd-to-even harmonic energy (`>2.2` indicates square/hollow clarinet or odd-ratio FM).
    pub odd_even_ratio: f32,
    /// Waveform correlation across repeated fresh triggers (`~1.0` = phase-reset, `<0.6` = free-running/chorus).
    pub phase_determinism: f32,
    /// Amplitude velocity sensitivity (`0.0..=1.0`).
    pub amp_vel_sens: f32,
    /// Spectral centroid jump from low (`vel=50`) to med-high (`vel=92`) velocity in octaves.
    pub vel_brightness_octaves: f32,
    /// Extra brightness/amplitude jump specifically from `vel=92` to `vel=122` (TB-303 Accent signature).
    pub accent_jump_score: f32,
    /// Estimated amplitude ADSR envelope.
    pub amp_adsr: AdsrSpec,
    /// Estimated brightness / filter-modulation ADSR envelope.
    pub mod_adsr: AdsrSpec,
    /// Brightness sweep from peak attack to sustain in octaves.
    pub brightness_sweep_octaves: f32,
    /// Base sustain spectral centroid in Hz at C4.
    pub sustain_centroid_hz: f32,
    /// Filter keytracking slope across `C2..C5` (`0.0..=1.1`).
    pub keytrack_slope: f32,
    /// Nonlinear chord intermodulation residual ratio (`||y(A+B) - y(A) - y(B)|| / ||y(A+B)||`).
    pub chord_nonlinearity: f32,
    /// Stereo Side/Mid RMS ratio (`0.0` = mono, `>0.12` = stereo chorus/unison/reverb).
    pub stereo_width: f32,
    /// Post-release reverberant tail ratio relative to sustain.
    pub reverb_tail_ratio: f32,
    /// High-frequency transient burst energy in first 20 ms relative to sustain.
    pub attack_transient_ratio: f32,
    /// Target RMS level on standard C4 probe.
    pub reference_rms: f32,
    /// Directly extracted de-pitched harmonic wavetable frames `[Attack, MidDecay, Sustain]`.
    pub extracted_frames: Vec<HarmonicFrame>,
}

/// Paired MIDI probe sequence and its captured ground-truth audio from the target synth.
#[derive(Clone)]
pub struct CapturedProbe {
    pub label: &'static str,
    pub weight: f32,
    pub total_frames: usize,
    pub events: Vec<MidiEvent>,
    pub audio: StereoBuffer,
}

/// Full active probe session output: quantitative `forensics` + multi-condition `training_probes`.
pub struct ProbeSession {
    pub sample_rate: f32,
    pub forensics: ProbeForensics,
    pub training_probes: Vec<CapturedProbe>,
}

/// Runs the 6-part Diagnostic MIDI Probe Suite on `oracle`.
pub fn run_active_probes(oracle: &dyn TargetOracle, sample_rate: f32) -> Result<ProbeSession, String> {
    let sr = sample_rate;
    let ms = |m: f32| ((m * 0.001) * sr).round() as usize;

    // 1. Multi-octave pitch probes: C2 (36), C3 (48), C4 (60), C5 (72)
    let note_frames = ms(580.0);
    let gate_frames = ms(380.0);
    let ev_note = |note: u8, vel: u8| {
        vec![
            MidiEvent::note_on(0, note, vel),
            MidiEvent::note_off(gate_frames, note),
        ]
    };

    let c2_ev = ev_note(36, 100);
    let c3_ev = ev_note(48, 100);
    let c4_ev = ev_note(60, 100);
    let c5_ev = ev_note(72, 100);

    let buf_c2 = oracle.render(sr, note_frames, &c2_ev)?;
    let buf_c3 = oracle.render(sr, note_frames, &c3_ev)?;
    let buf_c4 = oracle.render(sr, note_frames, &c4_ev)?;
    let buf_c4_repeat = oracle.render(sr, note_frames, &c4_ev)?;
    let buf_c5 = oracle.render(sr, note_frames, &c5_ev)?;

    // 2. Velocity & Accent Ramp on C3 (vel 50, 92, 122)
    let ev_v50 = ev_note(48, 50);
    let ev_v92 = ev_note(48, 92);
    let ev_v122 = ev_note(48, 122);
    let buf_v50 = oracle.render(sr, note_frames, &ev_v50)?;
    let buf_v92 = oracle.render(sr, note_frames, &ev_v92)?;
    let buf_v122 = oracle.render(sr, note_frames, &ev_v122)?;

    // 3. Staccato vs Long-Gate Envelope & Reverb Tail Probe on C4
    let stac_total = ms(420.0);
    let stac_ev = vec![
        MidiEvent::note_on(0, 60, 100),
        MidiEvent::note_off(ms(75.0), 60),
    ];
    let buf_stac = oracle.render(sr, stac_total, &stac_ev)?;

    // 4. Legato Overlap Probe: C2 (0..320ms) overlapped by C3 (150..460ms)
    let leg_total = ms(560.0);
    let leg_ev = vec![
        MidiEvent::note_on(0, 36, 96),
        MidiEvent::note_on(ms(150.0), 48, 118),
        MidiEvent::note_off(ms(260.0), 36),
        MidiEvent::note_off(ms(440.0), 48),
    ];
    let buf_legato = oracle.render(sr, leg_total, &leg_ev)?;

    // 5. Polyphonic Chord Superposition Probe: C3 (48) + G3 (55)
    let g3_ev = ev_note(55, 100);
    let chord_ev = vec![
        MidiEvent::note_on(0, 48, 100),
        MidiEvent::note_on(0, 55, 100),
        MidiEvent::note_off(gate_frames, 48),
        MidiEvent::note_off(gate_frames, 55),
    ];
    let buf_g3 = oracle.render(sr, note_frames, &g3_ev)?;
    let buf_chord = oracle.render(sr, note_frames, &chord_ev)?;

    // --- Compute Acoustic Forensics ---
    let mono_c2 = buf_c2.mono();
    let mono_c3 = buf_c3.mono();
    let mono_c4 = buf_c4.mono();
    let mono_c4_rep = buf_c4_repeat.mono();
    let mono_c5 = buf_c5.mono();

    // A. Phase determinism (Pearson correlation between two fresh renders of C4)
    let phase_determinism = pearson_corr(&mono_c4[..gate_frames], &mono_c4_rep[..gate_frames]);

    // B. Exact pitch-synchronous harmonic projection on C3 (130.81 Hz -> 48 harmonics fit well below 24 kHz!)
    let f0_c3 = midi_to_hz(48.0);
    let (frame_early, harm_early) = extract_harmonic_frame(&mono_c3, sr, f0_c3, ms(12.0), ms(65.0), 48);
    let (frame_mid, harm_mid) = extract_harmonic_frame(&mono_c3, sr, f0_c3, ms(85.0), ms(175.0), 48);
    let (frame_late, harm_late) = extract_harmonic_frame(&mono_c3, sr, f0_c3, ms(210.0), ms(340.0), 48);
    let harmonicity_ratio = ((harm_early + harm_mid + harm_late) / 3.0).clamp(0.0, 1.0);

    let mut odd_e = 0.0f32;
    let mut even_e = 0.0f32;
    for (idx, &m) in frame_mid.magnitudes.iter().enumerate() {
        let h = idx + 1;
        if h % 2 == 1 {
            odd_e += m * m;
        } else {
            even_e += m * m;
        }
    }
    let odd_even_ratio = (odd_e / (even_e + 1e-5)).sqrt().clamp(0.1, 20.0);

    // C. Amplitude & Brightness ADSR estimation from C4 + Staccato probes
    let (amp_adsr, reverb_tail_ratio, attack_transient_ratio) =
        estimate_amp_adsr(&mono_c4, &buf_stac.mono(), sr, gate_frames, ms(75.0));

    let cent_c2 = spectral_centroid(&mono_c2[ms(90.0)..ms(260.0)], sr);
    let cent_c3_early = spectral_centroid(&mono_c3[ms(10.0)..ms(55.0)], sr);
    let cent_c3_late = spectral_centroid(&mono_c3[ms(200.0)..ms(340.0)], sr);
    let cent_c4_early = spectral_centroid(&mono_c4[ms(10.0)..ms(55.0)], sr);
    let cent_c4_late = spectral_centroid(&mono_c4[ms(200.0)..ms(340.0)], sr);
    let cent_c5 = spectral_centroid(&mono_c5[ms(90.0)..ms(260.0)], sr);

    let sustain_centroid_hz = cent_c4_late.clamp(80.0, 14_000.0);
    let brightness_sweep_octaves = (cent_c4_early / cent_c4_late.max(60.0))
        .max(0.25)
        .log2()
        .clamp(-2.0, 5.5);

    // Keytracking slope across 3 octaves (C2 -> C5 = 3.0 octaves)
    let cent_oct_span = (cent_c5 / cent_c2.max(50.0)).max(1.0).log2();
    let keytrack_slope = (cent_oct_span / 3.0).clamp(0.0, 1.15);

    let mod_decay_est = estimate_brightness_decay_ms(&mono_c3, sr, gate_frames);
    let mod_adsr = AdsrSpec {
        attack_ms: amp_adsr.attack_ms.min(25.0),
        decay_ms: mod_decay_est,
        sustain: if brightness_sweep_octaves > 0.35 {
            0.12
        } else {
            amp_adsr.sustain
        },
        release_ms: amp_adsr.release_ms,
        curve: 0.30,
    };

    // D. Velocity & 303 Accent forensics
    let rms_v50 = buf_v50.rms().max(1e-5);
    let rms_v92 = buf_v92.rms().max(1e-5);
    let rms_v122 = buf_v122.rms().max(1e-5);
    // Velocity ratio 50/92 = 0.543 -> if full linear vel_sens=1.0, rms_v50/rms_v92 ~= 0.54; if vel_sens=0.0, ~= 1.0
    let vel_ratio = (rms_v50 / rms_v92).clamp(0.15, 1.05);
    let amp_vel_sens = ((1.0 - vel_ratio) / (1.0 - 50.0 / 92.0)).clamp(0.0, 1.0);

    let cent_v50 = spectral_centroid(&buf_v50.mono()[ms(12.0)..ms(90.0)], sr);
    let cent_v92 = spectral_centroid(&buf_v92.mono()[ms(12.0)..ms(90.0)], sr);
    let cent_v122 = spectral_centroid(&buf_v122.mono()[ms(12.0)..ms(90.0)], sr);
    let vel_brightness_octaves = (cent_v92 / cent_v50.max(60.0)).max(0.5).log2().clamp(0.0, 3.5);
    let accent_oct_jump = (cent_v122 / cent_v92.max(60.0)).max(0.8).log2();
    let accent_amp_jump = (rms_v122 / rms_v92).max(0.8) - 1.0;
    let accent_jump_score = (accent_oct_jump * 0.8 + accent_amp_jump * 1.2).clamp(0.0, 3.0);

    // E. Mono-Legato vs Polyphonic & Glide detection
    // In `buf_chord` (C3 + G3 simultaneous), check if BOTH C3 (130.81 Hz) and G3 (196.00 Hz) fundamentals sound!
    let mono_chord = buf_chord.mono();
    let stereo_freq_mag = |b: &StereoBuffer, f_hz: f32| -> f32 {
        let r_end = ms(280.0).min(b.len());
        let r_start = ms(80.0).min(r_end);
        let ml = single_freq_mag(&b.left[r_start..r_end], sr, f_hz);
        let mr = single_freq_mag(&b.right[r_start..r_end], sr, f_hz);
        (0.5 * (ml * ml + mr * mr)).sqrt()
    };
    let e_c3_in_chord = stereo_freq_mag(&buf_chord, midi_to_hz(48.0));
    let e_g3_in_chord = stereo_freq_mag(&buf_chord, midi_to_hz(55.0));
    let e_c3_solo = stereo_freq_mag(&buf_c3, midi_to_hz(48.0)).max(1e-5);
    let e_g3_solo = stereo_freq_mag(&buf_g3, midi_to_hz(55.0)).max(1e-5);

    let both_notes_present =
        (e_c3_in_chord / e_c3_solo) > 0.30 && (e_g3_in_chord / e_g3_solo) > 0.30;

    let mono_leg = buf_legato.mono();
    let (detected_voice_mode, estimated_glide_ms) = if !both_notes_present {
        // Monophonic! Measure how quickly pitch reaches C3 after ms(150.0)
        let glide = estimate_legato_glide_ms(&mono_leg, sr, ms(150.0));
        (VoiceMode::MonoLegatoAcid, glide)
    } else {
        (VoiceMode::Polyphonic, 0.0)
    };

    // F. Nonlinear chord intermodulation residual & stereo width
    let mono_g3 = buf_g3.mono();
    let mut diff_e = 0.0f32;
    let mut chord_e = 0.0f32;
    for i in 0..gate_frames.min(mono_chord.len()) {
        let lin_sum = mono_c3[i] + mono_g3[i];
        let d = mono_chord[i] - lin_sum;
        diff_e += d * d;
        chord_e += mono_chord[i] * mono_chord[i];
    }
    let chord_nonlinearity = if both_notes_present && chord_e > 1e-8 {
        (diff_e / chord_e).sqrt().clamp(0.0, 2.0)
    } else {
        0.0
    };

    let stereo_width = (buf_c3.stereo_side_mid_ratio() + buf_c4.stereo_side_mid_ratio()) * 0.5;
    let reference_rms = buf_c4.rms();

    let extracted_frames = if (cent_c3_early - cent_c3_late).abs() < 35.0 {
        vec![frame_mid]
    } else {
        vec![frame_early, frame_mid, frame_late]
    };

    let forensics = ProbeForensics {
        detected_voice_mode,
        estimated_glide_ms,
        harmonicity_ratio,
        odd_even_ratio,
        phase_determinism,
        amp_vel_sens,
        vel_brightness_octaves,
        accent_jump_score,
        amp_adsr,
        mod_adsr,
        brightness_sweep_octaves,
        sustain_centroid_hz,
        keytrack_slope,
        chord_nonlinearity,
        stereo_width,
        reverb_tail_ratio,
        attack_transient_ratio,
        reference_rms,
        extracted_frames,
    };

    // Build compact, rich multi-condition training probe bank (~2.8s total audio across 5 key tests)
    // so inner-loop optimization fits across octaves, velocities, and articulation simultaneously!
    let mut training_probes = vec![
        CapturedProbe {
            label: "C2_low_reg",
            weight: 1.0,
            total_frames: note_frames,
            events: c2_ev,
            audio: buf_c2,
        },
        CapturedProbe {
            label: "C4_mid_reg",
            weight: 1.25,
            total_frames: note_frames,
            events: c4_ev,
            audio: buf_c4,
        },
        CapturedProbe {
            label: "C5_high_reg",
            weight: 0.9,
            total_frames: note_frames,
            events: c5_ev,
            audio: buf_c5,
        },
        CapturedProbe {
            label: "C3_soft_vel50",
            weight: 0.85,
            total_frames: note_frames,
            events: ev_v50,
            audio: buf_v50,
        },
    ];

    if detected_voice_mode == VoiceMode::MonoLegatoAcid {
        training_probes.push(CapturedProbe {
            label: "Legato_Accent_Slide",
            weight: 1.35,
            total_frames: leg_total,
            events: leg_ev,
            audio: buf_legato,
        });
    } else {
        training_probes.push(CapturedProbe {
            label: "Poly_Chord_C3_G3",
            weight: 1.15,
            total_frames: note_frames,
            events: chord_ev,
            audio: buf_chord,
        });
    }

    Ok(ProbeSession {
        sample_rate: sr,
        forensics,
        training_probes,
    })
}

fn pearson_corr(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut ea = 0.0f32;
    let mut eb = 0.0f32;
    for i in 0..n {
        dot += a[i] * b[i];
        ea += a[i] * a[i];
        eb += b[i] * b[i];
    }
    if ea < 1e-10 || eb < 1e-10 {
        0.0
    } else {
        (dot / (ea.sqrt() * eb.sqrt())).abs().clamp(0.0, 1.0)
    }
}

/// Projects `signal[start..end]` onto exact integer multiples `k * f0` (`1..=max_harmonics`),
/// returning a normalized `HarmonicFrame` and the fraction of window energy explained by harmonics.
fn extract_harmonic_frame(
    signal: &[f32],
    sr: f32,
    f0: f32,
    start: usize,
    end: usize,
    max_harmonics: usize,
) -> (HarmonicFrame, f32) {
    let s = start.min(signal.len().saturating_sub(1));
    let e = end.min(signal.len()).max(s + 1);
    let slice = &signal[s..e];
    let n = slice.len() as f32;

    let mut total_win_energy = 0.0f32;
    let mut win_sum = 0.0f32;
    let mut windowed = Vec::with_capacity(slice.len());
    for (i, &x) in slice.iter().enumerate() {
        let w = 0.5 * (1.0 - (TAU * i as f32 / n).cos());
        let wx = x * w;
        windowed.push(wx);
        total_win_energy += wx * wx;
        win_sum += w;
    }
    let norm = 2.0 / win_sum.max(1.0);

    let mut magnitudes = Vec::with_capacity(max_harmonics);
    let mut phases = Vec::with_capacity(max_harmonics);
    let mut harm_energy = 0.0f32;

    // Align phase relative to fundamental (H1) so morphing across frames never cancels phases!
    let mut h1_phase = 0.0f32;

    for h in 1..=max_harmonics {
        let freq = f0 * (h as f32);
        if freq >= sr * 0.45 {
            magnitudes.push(0.0);
            phases.push(0.0);
            continue;
        }
        let omega = TAU * freq / sr;
        let mut re = 0.0f32;
        let mut im = 0.0f32;
        for (i, &wx) in windowed.iter().enumerate() {
            let ang = omega * (i as f32);
            re += wx * ang.cos();
            im -= wx * ang.sin();
        }
        let a_cos = re * norm;
        let b_sin = -im * norm;
        let mag = (a_cos * a_cos + b_sin * b_sin).sqrt();
        // In dsp.rs: sin(h * theta + ph) = cos(ph)*sin(h*theta) + sin(ph)*cos(h*theta)
        // Here signal ~= a_cos * cos(h*theta) + b_sin * sin(h*theta) -> ph = atan2(a_cos, b_sin)
        let raw_ph = a_cos.atan2(b_sin);
        if h == 1 {
            h1_phase = raw_ph;
        }
        let aligned_ph = raw_ph - (h as f32) * h1_phase;

        magnitudes.push(mag);
        phases.push(aligned_ph);
        harm_energy += 0.5 * mag * mag;
    }

    let mean_win_power = total_win_energy / (slice.len().max(1) as f32) * 2.66; // Hann window ENBW compensation
    let harmonicity = if mean_win_power > 1e-10 {
        (harm_energy / mean_win_power).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let peak_mag = magnitudes.iter().copied().fold(0.0f32, f32::max).max(1e-6);
    for m in &mut magnitudes {
        *m /= peak_mag;
    }

    (
        HarmonicFrame {
            magnitudes,
            phases,
        },
        harmonicity,
    )
}

fn single_freq_mag(slice: &[f32], sr: f32, freq: f32) -> f32 {
    if slice.is_empty() {
        return 0.0;
    }
    let omega = TAU * freq / sr;
    let mut re = 0.0f32;
    let mut im = 0.0f32;
    for (i, &x) in slice.iter().enumerate() {
        let ang = omega * (i as f32);
        re += x * ang.cos();
        im -= x * ang.sin();
    }
    2.0 * (re * re + im * im).sqrt() / (slice.len() as f32)
}

fn spectral_centroid(slice: &[f32], sr: f32) -> f32 {
    if slice.len() < 64 {
        return 400.0;
    }
    // Fast zero-crossing + 1st-difference energy estimator corroborated by band probes
    let mut num = 0.0f32;
    let mut den = 0.0f32;
    let test_freqs = [
        80.0, 160.0, 320.0, 640.0, 1000.0, 1600.0, 2500.0, 4000.0, 6400.0, 10_000.0,
    ];
    for &f in &test_freqs {
        if f < sr * 0.45 {
            let m = single_freq_mag(slice, sr, f);
            let e = m + 1e-5;
            num += f * e;
            den += e;
        }
    }
    // Also check derivative RMS ratio (Parseval's theorem exact RMS frequency!)
    let mut x_sq = 0.0f32;
    let mut dx_sq = 0.0f32;
    for i in 1..slice.len() {
        x_sq += slice[i] * slice[i];
        let d = slice[i] - slice[i - 1];
        dx_sq += d * d;
    }
    let rms_freq = if x_sq > 1e-10 {
        (sr / TAU) * (dx_sq / x_sq).sqrt()
    } else {
        num / den.max(1e-5)
    };
    rms_freq.clamp(60.0, 14_000.0)
}

fn estimate_amp_adsr(
    long_note: &[f32],
    stac_note: &[f32],
    sr: f32,
    gate_frames: usize,
    stac_gate: usize,
) -> (AdsrSpec, f32, f32) {
    let hop = ((0.004 * sr) as usize).max(32); // 4 ms envelope frames
    let env: Vec<f32> = long_note
        .chunks(hop)
        .map(|c| (c.iter().map(|x| x * x).sum::<f32>() / c.len().max(1) as f32).sqrt())
        .collect();
    let frame_ms = (hop as f32 / sr) * 1000.0;
    let gate_idx = (gate_frames / hop).min(env.len().saturating_sub(1));

    let peak_idx = env[..gate_idx.max(1)]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let peak_val = env.get(peak_idx).copied().unwrap_or(0.01).max(1e-5);

    // Attack: first frame >= 0.90 * peak_val
    let atk_idx = env[..=peak_idx]
        .iter()
        .position(|&v| v >= 0.90 * peak_val)
        .unwrap_or(peak_idx);
    let attack_ms = ((atk_idx as f32 + 0.5) * frame_ms).clamp(0.8, 800.0);

    // Sustain level: mean of last 20% before gate-off
    let sus_start = (gate_idx * 4 / 5).max(peak_idx).min(gate_idx);
    let sus_slice = &env[sus_start..gate_idx.max(sus_start + 1)];
    let sus_abs = sus_slice.iter().sum::<f32>() / (sus_slice.len().max(1) as f32);
    let sustain = (sus_abs / peak_val).clamp(0.0, 1.0);

    // Decay: time from peak_idx to reach `sustain + 0.25 * (1 - sustain)`
    let target_dec = peak_val * (sustain + 0.25 * (1.0 - sustain));
    let dec_offset = env[peak_idx..gate_idx.max(peak_idx + 1)]
        .iter()
        .position(|&v| v <= target_dec)
        .unwrap_or(gate_idx.saturating_sub(peak_idx));
    let decay_ms = ((dec_offset as f32 + 1.0) * frame_ms * 1.45).clamp(15.0, 2500.0);

    // Release: after gate_idx to drop to 10% of pre-release level
    let pre_rel = env.get(gate_idx.saturating_sub(1)).copied().unwrap_or(sus_abs).max(peak_val * 0.15);
    let rel_offset = env[gate_idx..]
        .iter()
        .position(|&v| v <= pre_rel * 0.12)
        .unwrap_or(env.len().saturating_sub(gate_idx));
    let release_ms = ((rel_offset as f32 + 1.0) * frame_ms * 1.15).clamp(8.0, 2000.0);

    // Check staccato late tail (200ms after 75ms note-off) for reverb/delay tail
    let stac_env: Vec<f32> = stac_note
        .chunks(hop)
        .map(|c| (c.iter().map(|x| x * x).sum::<f32>() / c.len().max(1) as f32).sqrt())
        .collect();
    let stac_off_idx = (stac_gate / hop).min(stac_env.len().saturating_sub(1));
    let tail_check_idx = (stac_off_idx + (180.0 / frame_ms) as usize).min(stac_env.len().saturating_sub(1));
    let reverb_tail_ratio = if tail_check_idx > stac_off_idx {
        (stac_env[tail_check_idx] / peak_val).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let first_20ms = env[..((20.0 / frame_ms) as usize).clamp(1, env.len())]
        .iter()
        .copied()
        .fold(0.0f32, f32::max);
    let attack_transient_ratio = (first_20ms / sus_abs.max(1e-4)).clamp(0.5, 10.0);

    (
        AdsrSpec {
            attack_ms,
            decay_ms,
            sustain,
            release_ms,
            curve: 0.32,
        },
        reverb_tail_ratio,
        attack_transient_ratio,
    )
}

fn estimate_brightness_decay_ms(signal: &[f32], sr: f32, gate_frames: usize) -> f32 {
    let win = ((0.020 * sr) as usize).max(128);
    let mut cents = Vec::new();
    let mut pos = 0;
    while pos + win < gate_frames.min(signal.len()) {
        cents.push(spectral_centroid(&signal[pos..pos + win], sr));
        pos += win;
    }
    if cents.len() < 3 {
        return 220.0;
    }
    let peak = cents.iter().copied().fold(0.0f32, f32::max);
    let end = *cents.last().unwrap_or(&peak);
    if peak <= end * 1.12 {
        return 350.0;
    }
    let thresh = end + 0.30 * (peak - end);
    let steps = cents.iter().position(|&c| c <= thresh).unwrap_or(cents.len() / 2);
    ((steps as f32 + 1.0) * 20.0 * 1.5).clamp(35.0, 1800.0)
}

fn estimate_legato_glide_ms(leg_mono: &[f32], sr: f32, step_frame: usize) -> f32 {
    let win = ((0.012 * sr) as usize).max(128);
    let f_c3 = midi_to_hz(48.0);
    let mut steps = 0usize;
    let mut cursor = step_frame;
    let peak_ref = single_freq_mag(
        &leg_mono[(step_frame + win * 8).min(leg_mono.len().saturating_sub(win))..],
        sr,
        f_c3,
    )
    .max(1e-4);

    while cursor + win < leg_mono.len() && steps < 18 {
        let m = single_freq_mag(&leg_mono[cursor..cursor + win], sr, f_c3);
        if m >= 0.72 * peak_ref {
            break;
        }
        steps += 1;
        cursor += win / 2;
    }
    ((steps as f32) * 6.0 + 12.0).clamp(10.0, 180.0)
}
