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
use simulacrum_core::{dsp::midi_to_hz, AdsrSpec, HarmonicFrame, LfoSpec, VoiceMode};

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
    /// High-order saturation / overdrive index (`0.0` = clean, `>0.4` = heavy distortion/clipping).
    pub distortion_index: f32,
    /// Normalized cubic waveform asymmetry (`-1.0..=1.0`, non-zero indicates asymmetric diode/tube bias).
    pub waveform_asymmetry: f32,
    /// Stereo Side/Mid RMS ratio (`0.0` = mono, `>0.12` = stereo chorus/unison/reverb).
    pub stereo_width: f32,
    /// Post-release reverberant tail ratio relative to sustain.
    pub reverb_tail_ratio: f32,
    /// High-frequency transient burst energy in first 20 ms relative to sustain.
    pub attack_transient_ratio: f32,
    /// Target RMS level on standard C4 probe.
    pub reference_rms: f32,
    /// Per-octave RMS across `[C2, C3, C4, C5]` for register eligibility analysis.
    pub register_rms: [f32; 4],
    /// Per-octave harmonicity across `[C2, C3, C4, C5]` for register eligibility analysis.
    pub register_harmonicity: [f32; 4],
    /// Extracted sub-audio LFO modulation (rate, shape, vibrato, tremolo, onset delay, tempo sync).
    pub extracted_lfo: LfoSpec,
    /// Extracted periodic filter-cutoff LFO depth in octaves (`0.0..=2.5`).
    pub extracted_lfo_filter_octaves: f32,
    /// Extracted periodic pulse-width modulation depth (`0.0..=0.4`).
    pub extracted_pwm_depth: f32,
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
pub fn run_active_probes(
    oracle: &dyn TargetOracle,
    sample_rate: f32,
) -> Result<ProbeSession, String> {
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

    // 5. Polyphonic Chord Superposition Probes:
    //    - C3 (48) + G3 (55) fifth for training & chord intermodulation forensics
    //    - C3 (48) + F#3 (54) tritone (zero shared harmonics!) for detune/vibrato-immune polyphony detection
    let g3_ev = ev_note(55, 100);
    let chord_ev = vec![
        MidiEvent::note_on(0, 48, 100),
        MidiEvent::note_on(0, 55, 100),
        MidiEvent::note_off(gate_frames, 48),
        MidiEvent::note_off(gate_frames, 55),
    ];
    let fs3_ev = ev_note(54, 100);
    let tritone_ev = vec![
        MidiEvent::note_on(0, 48, 100),
        MidiEvent::note_on(0, 54, 100),
        MidiEvent::note_off(gate_frames, 48),
        MidiEvent::note_off(gate_frames, 54),
    ];
    let buf_g3 = oracle.render(sr, note_frames, &g3_ev)?;
    let buf_chord = oracle.render(sr, note_frames, &chord_ev)?;
    let buf_fs3 = oracle.render(sr, note_frames, &fs3_ev)?;
    let buf_tritone = oracle.render(sr, note_frames, &tritone_ev)?;

    // 6. Sustained 2.4-second C4 LFO / Vibrato / Tremolo / Filter-Wobble / Tempo-Sync Probe
    let sust_gate = ms(2250.0);
    let sust_total = ms(2400.0);
    let sust_ev = vec![
        MidiEvent::note_on(0, 60, 100),
        MidiEvent::note_off(sust_gate, 60),
    ];
    let buf_sust_100 = oracle.render_with_bpm(sr, sust_total, 100.0, &sust_ev)?;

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
    let (frame_early, harm_early) =
        extract_harmonic_frame(&mono_c3, sr, f0_c3, ms(12.0), ms(65.0), 48);
    let (frame_mid, harm_mid) =
        extract_harmonic_frame(&mono_c3, sr, f0_c3, ms(85.0), ms(175.0), 48);
    let (frame_late, harm_late) =
        extract_harmonic_frame(&mono_c3, sr, f0_c3, ms(210.0), ms(340.0), 48);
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
    let vel_brightness_octaves = (cent_v92 / cent_v50.max(60.0))
        .max(0.5)
        .log2()
        .clamp(0.0, 3.5);
    let accent_oct_jump = (cent_v122 / cent_v92.max(60.0)).max(0.8).log2();
    let accent_amp_jump = (rms_v122 / rms_v92).max(0.8) - 1.0;
    let accent_jump_score = (accent_oct_jump * 0.8 + accent_amp_jump * 1.2).clamp(0.0, 3.0);

    // E. Mono-Legato vs Polyphonic & Glide detection
    // Use the non-harmonic tritone dyad C3 (48) + F#3 (54) across a ±36-cent detune/vibrato-tolerant
    // multi-harmonic comb (H1..H3) so wide stereo/vibrato ensemble pads are never misclassified as mono!
    let mono_chord = buf_chord.mono();
    let stereo_comb_energy = |b: &StereoBuffer, midi_note: f32| -> f32 {
        let r_end = ms(350.0).min(b.len());
        let r_start = ms(70.0).min(r_end);
        let cent_offsets = [-0.36f32, -0.18, 0.0, 0.18, 0.36];
        let harm_weights = [(1.0f32, 1.0f32), (2.0, 0.70), (3.0, 0.45)];
        let mut best_pitch_e = 0.0f32;
        for &semi_off in &cent_offsets {
            let f0 = midi_to_hz(midi_note + semi_off);
            let mut e_acc = 0.0f32;
            for &(h, w) in &harm_weights {
                let fh = f0 * h;
                if fh < sr * 0.45 {
                    let ml = single_freq_mag(&b.left[r_start..r_end], sr, fh);
                    let mr = single_freq_mag(&b.right[r_start..r_end], sr, fh);
                    e_acc += w * (0.5 * (ml * ml + mr * mr)).sqrt();
                }
            }
            if e_acc > best_pitch_e {
                best_pitch_e = e_acc;
            }
        }
        best_pitch_e
    };
    let e_c3_in_tri = stereo_comb_energy(&buf_tritone, 48.0);
    let e_fs3_in_tri = stereo_comb_energy(&buf_tritone, 54.0);
    let e_c3_solo = stereo_comb_energy(&buf_c3, 48.0).max(1e-5);
    let e_fs3_solo = stereo_comb_energy(&buf_fs3, 54.0).max(1e-5);

    let both_notes_present = (e_c3_in_tri / e_c3_solo) > 0.24 && (e_fs3_in_tri / e_fs3_solo) > 0.24;

    let mono_leg = buf_legato.mono();
    let (detected_voice_mode, estimated_glide_ms) = if !both_notes_present {
        // Monophonic! Measure true RC pitch slide duration from C2 (36) -> C3 (48) after ms(150.0)
        let glide = estimate_legato_glide_ms(&mono_leg, sr, ms(150.0));
        (VoiceMode::MonoLegatoAcid, glide)
    } else {
        (VoiceMode::Polyphonic, 0.0)
    };

    // F. Nonlinear chord intermodulation residual, high-order distortion forensics, & stereo width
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

    let (distortion_index, waveform_asymmetry) = estimate_distortion_forensics(
        &mono_c2,
        &mono_c3,
        &frame_mid,
        chord_nonlinearity,
        gate_frames,
    );

    // Per-octave register audibility & harmonicity across [C2, C3, C4, C5]
    let (_, harm_c2) =
        extract_harmonic_frame(&mono_c2, sr, midi_to_hz(36.0), ms(60.0), ms(280.0), 32);
    let (_, harm_c4) =
        extract_harmonic_frame(&mono_c4, sr, midi_to_hz(60.0), ms(60.0), ms(280.0), 32);
    let (_, harm_c5) =
        extract_harmonic_frame(&mono_c5, sr, midi_to_hz(72.0), ms(60.0), ms(280.0), 24);
    let register_rms = [buf_c2.rms(), buf_c3.rms(), buf_c4.rms(), buf_c5.rms()];
    let register_harmonicity = [harm_c2, harmonicity_ratio, harm_c4, harm_c5];

    // G. Sub-audio LFO (vibrato, tremolo, filter wobble, PWM) & host tempo-sync extraction
    let (mut extracted_lfo, extracted_lfo_filter_octaves, extracted_pwm_depth) =
        extract_lfo_modulation(&buf_sust_100, sr, sust_gate);

    let lfo_is_active = extracted_lfo.pitch_vibrato_cents >= 3.0
        || extracted_lfo.amp_tremolo >= 0.05
        || extracted_lfo_filter_octaves >= 0.10
        || extracted_pwm_depth >= 0.05;

    if lfo_is_active && oracle.supports_host_tempo() {
        let tempo_total = ms(1800.0);
        let tempo_gate = ms(1680.0);
        let tempo_ev = vec![
            MidiEvent::note_on(0, 60, 100),
            MidiEvent::note_off(tempo_gate, 60),
        ];
        if let Ok(buf_sust_140) = oracle.render_with_bpm(sr, tempo_total, 140.0, &tempo_ev) {
            let (lfo_140, _, _) = extract_lfo_modulation(&buf_sust_140, sr, tempo_gate);
            let ratio = lfo_140.rate_hz / extracted_lfo.rate_hz.max(0.05);
            // 140 BPM / 100 BPM = 1.40x -> check if LFO frequency tracks host BPM!
            if (1.26..=1.54).contains(&ratio) {
                let (div_label, hz_at_120) = snap_tempo_division(extracted_lfo.rate_hz, 100.0);
                extracted_lfo.tempo_sync = true;
                extracted_lfo.sync_division = Some(div_label.to_string());
                extracted_lfo.rate_hz = hz_at_120;
            }
        }
    }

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
        distortion_index,
        waveform_asymmetry,
        stereo_width,
        reverb_tail_ratio,
        attack_transient_ratio,
        reference_rms,
        register_rms,
        register_harmonicity,
        extracted_lfo,
        extracted_lfo_filter_octaves,
        extracted_pwm_depth,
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

    (HarmonicFrame { magnitudes, phases }, harmonicity)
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
    let pre_rel = env
        .get(gate_idx.saturating_sub(1))
        .copied()
        .unwrap_or(sus_abs)
        .max(peak_val * 0.15);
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
    let tail_check_idx =
        (stac_off_idx + (180.0 / frame_ms) as usize).min(stac_env.len().saturating_sub(1));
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
    let steps = cents
        .iter()
        .position(|&c| c <= thresh)
        .unwrap_or(cents.len() / 2);
    ((steps as f32 + 1.0) * 20.0 * 1.5).clamp(35.0, 1800.0)
}

fn estimate_legato_glide_ms(leg_mono: &[f32], sr: f32, step_frame: usize) -> f32 {
    // Subharmonic-vetoed pitch tracker from C2 (36) -> C3 (48):
    // Prevents C2's 2nd harmonic (130.81 Hz == C3 fundamental!) from triggering an early false match on sawtooth/distorted patches.
    let win = ((0.016 * sr) as usize).max(256);
    let hop = ((0.005 * sr) as usize).max(64);
    let step_ms = (hop as f32 / sr) * 1000.0;

    let dominant_note = |slice: &[f32]| -> f32 {
        let mut best_n = 36.0f32;
        let mut best_score = f32::MIN;
        let mut n = 36.0f32;
        while n <= 48.05 {
            let f0 = midi_to_hz(n);
            let m1 = single_freq_mag(slice, sr, f0);
            let m2 = single_freq_mag(slice, sr, f0 * 2.0);
            let m3 = single_freq_mag(slice, sr, f0 * 3.0);
            let m_sub = single_freq_mag(slice, sr, f0 * 0.5);
            let m_15 = single_freq_mag(slice, sr, f0 * 1.5);
            let score = m1 + 0.55 * m2 + 0.35 * m3 - 0.95 * m_sub - 0.45 * m_15;
            if score > best_score {
                best_score = score;
                best_n = n;
            }
            n += 0.5;
        }
        best_n
    };

    // Target threshold: 63.2% (`1 - 1/e` RC time constant) of the 12-semitone jump (36 -> 43.6)
    let rc_target_note = 43.6f32;
    let mut cursor = step_frame;
    let mut steps = 0usize;
    while cursor + win < leg_mono.len() && steps < 42 {
        let cur_note = dominant_note(&leg_mono[cursor..cursor + win]);
        if cur_note >= rc_target_note {
            break;
        }
        steps += 1;
        cursor += hop;
    }
    ((steps as f32) * step_ms + 4.0).clamp(4.0, 220.0)
}

/// Estimates saturation/clipping severity (`0.0..=1.5`) and cubic waveform skew (`-1.0..=1.0`).
fn estimate_distortion_forensics(
    mono_c2: &[f32],
    mono_c3: &[f32],
    frame_mid: &HarmonicFrame,
    chord_nonlinearity: f32,
    gate_frames: usize,
) -> (f32, f32) {
    // 1. High-harmonic tail ratio (`H10..H36` vs `H1..H4`): heavy post-filter clipping/overdrive
    //    injects dense upper harmonics slower than a natural `1/n` sawtooth roll-off.
    let mut low_h = 0.0f32;
    let mut high_h = 0.0f32;
    for (idx, &m) in frame_mid.magnitudes.iter().enumerate() {
        let h = idx + 1;
        if h <= 4 {
            low_h += m * m;
        } else if (10..=36).contains(&h) {
            high_h += m * m;
        }
    }
    let hf_ratio = (high_h / (low_h + 1e-6)).sqrt();

    // 2. Waveform crest factor (`peak / rms`) & normalized skewness on sustained C2/C3
    let end = gate_frames.min(mono_c2.len()).min(mono_c3.len());
    let start = (end / 5).min(end.saturating_sub(1));
    let slice = &mono_c2[start..end];
    let n = slice.len().max(1) as f32;
    let mean = slice.iter().sum::<f32>() / n;
    let mut m2 = 0.0f32;
    let mut m3 = 0.0f32;
    let mut peak = 0.0f32;
    for &x in slice {
        let d = x - mean;
        m2 += d * d;
        m3 += d * d * d;
        peak = peak.max(d.abs());
    }
    let rms = (m2 / n).sqrt().max(1e-6);
    let crest = peak / rms; // Square/hard-clipped ~ 1.0..1.35; clean resonant filter/saw ~ 1.7..2.8
    let crest_compression = ((1.85 - crest) / 0.85).clamp(0.0, 1.0);
    let skew = ((m3 / n) / (rms * rms * rms)).clamp(-1.5, 1.5);

    let dist_idx =
        (hf_ratio * 1.15 + crest_compression * 0.45 + chord_nonlinearity * 0.55).clamp(0.0, 1.5);
    (dist_idx, (skew * 0.65).clamp(-1.0, 1.0))
}

fn single_freq_complex(slice: &[f32], sr: f32, freq: f32) -> (f32, f32) {
    if slice.is_empty() {
        return (0.0, 0.0);
    }
    let omega = TAU * freq / sr;
    let n = slice.len() as f32;
    let mut re = 0.0f32;
    let mut im = 0.0f32;
    for (i, &x) in slice.iter().enumerate() {
        let w = 0.5 * (1.0 - (TAU * i as f32 / n).cos());
        let ang = omega * (i as f32);
        re += x * w * ang.cos();
        im -= x * w * ang.sin();
    }
    let scale = 4.0 / n.max(1.0);
    (re * scale, im * scale)
}

/// Detrends a 100 Hz control-rate trajectory with a symmetric moving-average window and searches `0.35..18.0 Hz`
/// for periodic LFO modulation, returning `(peak_rate_hz, peak_amplitude, snr_ratio, shape_0_to_1)`.
fn analyze_lfo_trajectory(traj: &[f32], frame_rate: f32) -> (f32, f32, f32, f32) {
    if traj.len() < 32 {
        return (4.5, 0.0, 0.0, 0.0);
    }
    let half_win = ((0.36 * frame_rate) as usize).max(4);
    let mut detrended = Vec::with_capacity(traj.len());
    for i in 0..traj.len() {
        let lo = i.saturating_sub(half_win);
        let hi = (i + half_win + 1).min(traj.len());
        let local_mean = traj[lo..hi].iter().sum::<f32>() / ((hi - lo) as f32);
        detrended.push(traj[i] - local_mean);
    }

    // Ignore boundary detrending edge transients (first & last 12 frames)
    let trim = 12.min(detrended.len() / 4);
    let core = &detrended[trim..detrended.len().saturating_sub(trim)];
    if core.len() < 24 {
        return (4.5, 0.0, 0.0, 0.0);
    }

    let mut powers = Vec::new();
    let mut best_f = 4.5f32;
    let mut best_amp = 0.0f32;
    let mut f = 0.35f32;
    while f <= 18.0 {
        let (re, im) = single_freq_complex(core, frame_rate, f);
        let amp = (re * re + im * im).sqrt();
        powers.push(amp * amp);
        if amp > best_amp {
            best_amp = amp;
            best_f = f;
        }
        f += 0.10;
    }

    powers.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let median_p = powers
        .get(powers.len() / 2)
        .copied()
        .unwrap_or(0.0)
        .max(1e-12);
    let peak_p = best_amp * best_amp;
    let snr = (peak_p / median_p).sqrt();

    // Estimate LFO waveform shape (`0.0` = Sine, `0.5` = Triangle, `1.0` = Stepped/Square/S&H)
    // from 3rd harmonic ratio of the LFO wave (`Triangle` has H3/H1 = 1/9 = 0.111; `Square/Stepped` has H3/H1 = 0.333).
    let shape = if best_f * 3.0 < frame_rate * 0.45 && best_amp > 1e-6 {
        let (r3, i3) = single_freq_complex(core, frame_rate, best_f * 3.0);
        let h3_ratio = (r3 * r3 + i3 * i3).sqrt() / best_amp;
        if h3_ratio < 0.055 {
            0.0
        } else if h3_ratio < 0.19 {
            0.5
        } else {
            1.0
        }
    } else {
        0.0
    };

    (best_f, best_amp, snr, shape)
}

/// Extracts sub-audio LFO modulation (`LfoSpec`, `filter_lfo_octaves`, `pwm_depth`) from a sustained C4 render.
fn extract_lfo_modulation(buf: &StereoBuffer, sr: f32, gate_frames: usize) -> (LfoSpec, f32, f32) {
    let mono = buf.mono();
    let hop = ((0.010 * sr) as usize).max(64); // 100 Hz trajectory sample rate
    let win = ((0.024 * sr) as usize).max(256);
    let frame_rate = sr / (hop as f32);
    let f0_c4 = midi_to_hz(60.0);

    let start_sample = ((0.075 * sr) as usize).min(gate_frames / 4);
    let end_sample = gate_frames
        .saturating_sub(win + hop)
        .min(mono.len().saturating_sub(win + hop));
    if end_sample <= start_sample + win * 4 {
        return (LfoSpec::default(), 0.0, 0.0);
    }

    let mut pitch_cents_traj = Vec::new();
    let mut rms_traj = Vec::new();
    let mut h1_mag_traj = Vec::new();
    let mut h2_mag_traj = Vec::new();
    let mut cent_oct_traj = Vec::new();
    let mut even_odd_traj = Vec::new();

    let mut prev_phases = [0.0f32; 3];
    let mut prev_mags = [0.0f32; 3];
    let mut has_prev = false;

    let mut pos = start_sample;
    while pos + win <= end_sample {
        let slice = &mono[pos..pos + win];
        let rms = (slice.iter().map(|x| x * x).sum::<f32>() / (slice.len() as f32)).sqrt();
        rms_traj.push(rms);

        let cent = spectral_centroid(slice, sr).max(60.0).log2();
        cent_oct_traj.push(cent);

        // Analytic heterodyne phase advance across H1, H2, H3 for sub-cent instantaneous pitch tracking!
        let mut cur_phases = [0.0f32; 3];
        let mut cur_mags = [0.0f32; 3];
        for k in 0..3 {
            let fk = f0_c4 * ((k + 1) as f32);
            let (re, im) = single_freq_complex(slice, sr, fk);
            cur_mags[k] = (re * re + im * im).sqrt();
            cur_phases[k] = im.atan2(re);
        }
        h1_mag_traj.push(cur_mags[0]);
        h2_mag_traj.push(cur_mags[1]);
        let even_ratio = cur_mags[1] / (cur_mags[0] + cur_mags[2] + 1e-5);
        even_odd_traj.push(even_ratio);

        if has_prev {
            let mut weighted_cents = 0.0f32;
            let mut w_sum = 0.0f32;
            for k in 0..3 {
                let fk = f0_c4 * ((k + 1) as f32);
                let expected_dphi = (TAU * fk * (hop as f32) / sr).rem_euclid(TAU);
                let mut err = (cur_phases[k] - prev_phases[k]).rem_euclid(TAU) - expected_dphi;
                while err > std::f32::consts::PI {
                    err -= TAU;
                }
                while err < -std::f32::consts::PI {
                    err += TAU;
                }
                let df_hz = err * sr / (TAU * (hop as f32));
                let inst_f0 = (fk + df_hz).max(fk * 0.8) / ((k + 1) as f32);
                let cents = 1200.0 * (inst_f0 / f0_c4).log2();
                let w = (cur_mags[k] * prev_mags[k]).sqrt();
                weighted_cents += cents * w;
                w_sum += w;
            }
            let frame_cents = if w_sum > 1e-6 {
                (weighted_cents / w_sum).clamp(-200.0, 200.0)
            } else {
                0.0
            };
            pitch_cents_traj.push(frame_cents);
        }
        prev_phases = cur_phases;
        prev_mags = cur_mags;
        has_prev = true;
        pos += hop;
    }

    let mean_rms = (rms_traj.iter().sum::<f32>() / (rms_traj.len().max(1) as f32)).max(1e-5);
    let norm_rms_traj: Vec<f32> = rms_traj.iter().map(|&r| r / mean_rms).collect();

    let (f_vib, amp_vib_cents, snr_vib, shape_vib) =
        analyze_lfo_trajectory(&pitch_cents_traj, frame_rate);
    let (f_trem, amp_trem_norm, snr_trem, shape_trem) =
        analyze_lfo_trajectory(&norm_rms_traj, frame_rate);
    let (f_h2, _, _, _) = analyze_lfo_trajectory(&h2_mag_traj, frame_rate);
    let (f_filt, amp_filt_oct, snr_filt, shape_filt) =
        analyze_lfo_trajectory(&cent_oct_traj, frame_rate);
    let (f_pwm, amp_pwm, snr_pwm, shape_pwm) = analyze_lfo_trajectory(&even_odd_traj, frame_rate);

    // Physics veto against dual-oscillator / unison detune beating:
    // Detune Δf causes H1 to beat at 1*Δf and H2 to beat at 2*Δf, whereas true VCA tremolo
    // modulates H1 and H2 coherently at the exact same LFO rate (`f_h2 ~= f_trem`).
    let h1_h2_same_rate = (f_h2 - f_trem).abs() <= 0.35 || (h1_mag_traj.iter().sum::<f32>() < 1e-4);
    let h1_h2_coherence = detrended_pearson_corr(&h1_mag_traj, &h2_mag_traj, frame_rate);
    let is_true_vca_tremolo = h1_h2_same_rate && h1_h2_coherence > 0.45;

    let vib_valid = snr_vib >= 3.0 && amp_vib_cents >= 2.8;
    let trem_valid = snr_trem >= 3.4 && amp_trem_norm >= 0.045 && is_true_vca_tremolo;
    let filt_valid = snr_filt >= 3.4 && amp_filt_oct >= 0.09 && (f_h2 - f_filt).abs() <= 0.45;
    let pwm_valid = snr_pwm >= 3.4 && amp_pwm >= 0.06 && !filt_valid && is_true_vca_tremolo;

    // Prioritize pitch vibrato & filter LFO first for selecting the primary LFO rate & shape
    let mut rate_hz = 4.5f32;
    let mut shape = 0.0f32;
    if vib_valid {
        rate_hz = f_vib;
        shape = shape_vib;
    } else if filt_valid {
        rate_hz = f_filt;
        shape = shape_filt;
    } else if trem_valid {
        rate_hz = f_trem;
        shape = shape_trem;
    } else if pwm_valid {
        rate_hz = f_pwm;
        shape = shape_pwm;
    }

    // Estimate LFO onset fade-in delay (`delay_onset_ms`) by comparing early vs late vibrato/modulation amplitude
    let delay_onset_ms = if vib_valid && pitch_cents_traj.len() >= 80 {
        let early_n = 28.min(pitch_cents_traj.len() / 3);
        let late_start = pitch_cents_traj.len() / 2;
        let std_dev = |s: &[f32]| -> f32 {
            let m = s.iter().sum::<f32>() / (s.len().max(1) as f32);
            (s.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / (s.len().max(1) as f32)).sqrt()
        };
        let early_std = std_dev(&pitch_cents_traj[..early_n]);
        let late_std = std_dev(&pitch_cents_traj[late_start..]).max(1e-4);
        if early_std < 0.55 * late_std {
            320.0
        } else if early_std < 0.80 * late_std {
            140.0
        } else {
            10.0
        }
    } else {
        25.0
    };

    let lfo = LfoSpec {
        rate_hz: rate_hz.clamp(0.2, 18.0),
        shape,
        pitch_vibrato_cents: if vib_valid {
            amp_vib_cents.clamp(0.0, 100.0)
        } else {
            0.0
        },
        amp_tremolo: if trem_valid {
            (amp_trem_norm * 1.8).clamp(0.0, 0.85)
        } else {
            0.0
        },
        delay_onset_ms,
        tempo_sync: false,
        sync_division: None,
    };
    let filter_oct = if filt_valid {
        amp_filt_oct.clamp(0.0, 2.5)
    } else {
        0.0
    };
    let pwm_depth = if pwm_valid {
        (amp_pwm * 0.65).clamp(0.0, 0.38)
    } else {
        0.0
    };

    (lfo, filter_oct, pwm_depth)
}

/// Computes signed Pearson correlation between two detrended 100 Hz trajectories.
fn detrended_pearson_corr(a: &[f32], b: &[f32], frame_rate: f32) -> f32 {
    let n = a.len().min(b.len());
    if n < 24 {
        return 0.0;
    }
    let half_win = ((0.36 * frame_rate) as usize).max(4);
    let detrend = |v: &[f32]| -> Vec<f32> {
        (0..n)
            .map(|i| {
                let lo = i.saturating_sub(half_win);
                let hi = (i + half_win + 1).min(n);
                let m = v[lo..hi].iter().sum::<f32>() / ((hi - lo) as f32);
                v[i] - m
            })
            .collect()
    };
    let da = detrend(a);
    let db = detrend(b);
    let trim = 10.min(n / 4);
    let sa = &da[trim..n - trim];
    let sb = &db[trim..n - trim];
    let mut dot = 0.0f32;
    let mut ea = 0.0f32;
    let mut eb = 0.0f32;
    for (&x, &y) in sa.iter().zip(sb) {
        dot += x * y;
        ea += x * x;
        eb += y * y;
    }
    if ea < 1e-12 || eb < 1e-12 {
        0.0
    } else {
        (dot / (ea.sqrt() * eb.sqrt())).clamp(-1.0, 1.0)
    }
}

/// Snaps a measured LFO frequency at `probe_bpm` to the nearest standard musical note division,
/// returning `(division_label, equivalent_hz_at_120_bpm)`.
fn snap_tempo_division(measured_hz: f32, probe_bpm: f32) -> (&'static str, f32) {
    let beats_per_sec = probe_bpm / 60.0;
    // (label, cycles_per_beat)
    let divisions: &[(&str, f32)] = &[
        ("1/1", 0.25),
        ("1/2", 0.50),
        ("1/4D", 2.0 / 3.0),
        ("1/4", 1.00),
        ("1/8D", 4.0 / 3.0),
        ("1/4T", 1.50),
        ("1/8", 2.00),
        ("1/8T", 3.00),
        ("1/16", 4.00),
        ("1/32", 8.00),
    ];
    let target_cpb = measured_hz / beats_per_sec.max(0.1);
    let mut best_label = "1/4";
    let mut best_cpb = 1.0f32;
    let mut best_err = f32::MAX;
    for &(label, cpb) in divisions {
        let err = (target_cpb.ln() - cpb.ln()).abs();
        if err < best_err {
            best_err = err;
            best_label = label;
            best_cpb = cpb;
        }
    }
    (best_label, best_cpb * (120.0 / 60.0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle::SimulacrumNativeOracle;
    use simulacrum_core::{SimulacrumEngine, VoiceMode};

    struct TempoSyncedVibratoOracle {
        pub base_patch: simulacrum_core::PatchSpec,
        /// Cycles per beat (`2.0` = `"1/8"` eighth-note LFO).
        pub cycles_per_beat: f32,
    }

    impl TargetOracle for TempoSyncedVibratoOracle {
        fn name(&self) -> &str {
            "tempo_synced_vibrato_test"
        }

        fn supports_host_tempo(&self) -> bool {
            true
        }

        fn render(
            &self,
            sample_rate: f32,
            total_frames: usize,
            events: &[MidiEvent],
        ) -> Result<StereoBuffer, String> {
            self.render_with_bpm(sample_rate, total_frames, 120.0, events)
        }

        fn render_with_bpm(
            &self,
            sample_rate: f32,
            total_frames: usize,
            bpm: f32,
            events: &[MidiEvent],
        ) -> Result<StereoBuffer, String> {
            let mut p = self.base_patch.clone();
            p.lfo.rate_hz = (bpm / 60.0) * self.cycles_per_beat;
            SimulacrumNativeOracle::new(p).render(sample_rate, total_frames, events)
        }
    }

    #[test]
    fn extracts_free_running_and_tempo_synced_lfo_plus_true_acid_glide() {
        // 1. Tempo-synced 1/8-note vibrato + tremolo LFO (`2.0` cycles/beat -> 3.33 Hz @ 100 BPM, 4.67 Hz @ 140 BPM)
        let mut patch = SimulacrumEngine::default_patch();
        patch.amp_env.sustain = 0.9;
        patch.lfo.pitch_vibrato_cents = 24.0;
        patch.lfo.amp_tremolo = 0.28;
        patch.lfo.delay_onset_ms = 20.0;

        let oracle = TempoSyncedVibratoOracle {
            base_patch: patch,
            cycles_per_beat: 2.0, // "1/8" -> 4.0 Hz @ 120 BPM
        };
        let session = run_active_probes(&oracle, 48_000.0).expect("probes succeed");
        assert!(
            session.forensics.extracted_lfo.tempo_sync,
            "expected tempo_sync=true, got {:?}",
            session.forensics.extracted_lfo
        );
        assert_eq!(
            session.forensics.extracted_lfo.sync_division.as_deref(),
            Some("1/8")
        );
        assert!(
            (session.forensics.extracted_lfo.rate_hz - 4.0).abs() < 0.2,
            "expected 4.0 Hz @ 120 BPM, got {}",
            session.forensics.extracted_lfo.rate_hz
        );
        assert!(
            session.forensics.extracted_lfo.pitch_vibrato_cents > 12.0,
            "expected vibrato extraction, got {}",
            session.forensics.extracted_lfo.pitch_vibrato_cents
        );

        // 2. Monophonic acid sawtooth with 65 ms RC glide must NOT report 12 ms due to C2's 2nd harmonic
        let mut acid = SimulacrumEngine::default_patch();
        acid.voice_mode = VoiceMode::MonoLegatoAcid;
        acid.glide_ms = 65.0;
        let acid_oracle = SimulacrumNativeOracle::new(acid);
        let acid_session = run_active_probes(&acid_oracle, 48_000.0).expect("acid probes succeed");
        assert_eq!(
            acid_session.forensics.detected_voice_mode,
            VoiceMode::MonoLegatoAcid
        );
        assert!(
            (40.0..=95.0).contains(&acid_session.forensics.estimated_glide_ms),
            "expected ~65ms RC glide, got {}ms",
            acid_session.forensics.estimated_glide_ms
        );
    }
}
