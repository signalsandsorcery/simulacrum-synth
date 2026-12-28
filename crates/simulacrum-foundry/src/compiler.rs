//! Bi-Level Neuro-Symbolic Inverse Synth Compiler (`simulacrum-foundry`).
//!
//! - **Outer Loop (Symbolic Architect):** Reads `ProbeForensics`, selects & configures candidate
//!   `PatchSpec` micro-synth topologies (`WavetableZdf`, `MonoAcidDiode`, `Fm4OpCluster`, `AnalogDualPoly`),
//!   and mutates the winning graph in Round 2 using spectral/temporal residual forensics.
//! - **Inner Loop (Parallel Continuous Solver):** Optimizes ONLY the `16..22` smooth continuous parameters
//!   active in each candidate topology via `rayon`-parallelized `SEP-CMA-ES` + Coordinate Polish,
//!   with analytical RMS gain projection.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use simulacrum_core::{
    default_waveshaper_curve, dsp::Rng32, AdsrSpec, FilterSpec, FilterTopology, FmGroupSpec,
    FmOperatorSpec, MasterFxSpec, PatchSpec, TransientNoiseSpec, VirtualAnalogSpec,
    VoiceGeneratorSpec, VoiceMode, WaveshaperSpec, WavetableSpec, WAVESHAPER_POINTS,
};

use crate::loss::{PerceptualAnalyzer, PerceptualMetrics, PrecomputedTarget, NUM_ERB_BANDS};
use crate::oracle::{SimulacrumNativeOracle, TargetOracle};
use crate::probe::{ProbeForensics, ProbeSession};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TopologyKind {
    ExtractedWavetableZdf,
    MonoAcidDiode303,
    Fm4OpHarmonicEp,
    Fm4OpMetallicBell,
    AnalogDualPolyOb,
}

impl TopologyKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::ExtractedWavetableZdf => "wavetable_zdf_hybrid",
            Self::MonoAcidDiode303 => "mono_acid_diode_303",
            Self::Fm4OpHarmonicEp => "fm_4op_harmonic_ep",
            Self::Fm4OpMetallicBell => "fm_4op_metallic_bell",
            Self::AnalogDualPolyOb => "analog_dual_poly_ob",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateScore {
    pub topology: String,
    pub train_loss: f32,
    pub train_stft_db: f32,
    pub train_erb_db: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompilationReport {
    pub patch_name: String,
    pub chosen_topology: String,
    pub candidate_scores: Vec<CandidateScore>,
    pub residual_mutations_applied: Vec<String>,
    pub final_train_metrics: PerceptualMetrics,
    pub compile_seconds: f32,
}

#[derive(Clone, Copy)]
pub struct CompilerConfig {
    pub generations: usize,
    pub population: usize,
    pub polish_steps: usize,
}

impl Default for CompilerConfig {
    fn default() -> Self {
        Self {
            generations: 18,
            population: 16,
            polish_steps: 2,
        }
    }
}

#[derive(Clone)]
struct PreparedProbe {
    weight: f32,
    total_frames: usize,
    events: Vec<crate::oracle::MidiEvent>,
    target: PrecomputedTarget,
    target_rms: f32,
}

/// Runs the full Bi-Level Inverse Synth Compiler on an active `ProbeSession`.
pub fn compile_patch_from_probes(
    patch_name: &str,
    category: &str,
    session: &ProbeSession,
    cfg: CompilerConfig,
) -> (PatchSpec, CompilationReport) {
    let t0 = std::time::Instant::now();
    let analyzer = PerceptualAnalyzer::new(session.sample_rate);
    let prepared: Vec<PreparedProbe> = session
        .training_probes
        .iter()
        .map(|p| PreparedProbe {
            weight: p.weight,
            total_frames: p.total_frames,
            events: p.events.clone(),
            target: analyzer.prepare_target(&p.audio),
            target_rms: p.audio.rms().max(1e-4),
        })
        .collect();

    // 1. OUTER LOOP (Round 1): Successive-Halving Topology Tournament!
    //    Stage 1a (Scout): evaluate all 4-5 candidate DSP topologies with a fast 4-generation scout pass
    //    so losing topologies are pruned early instead of burning 80% of compute on poor architectures.
    let candidates = architect_propose_topologies(patch_name, category, &session.forensics);
    let use_scout = cfg.generations >= 8 && candidates.len() > 2;

    let mut candidate_scores = Vec::new();
    let mut best_patch: Option<PatchSpec> = None;
    let mut best_kind = TopologyKind::ExtractedWavetableZdf;
    let mut best_metrics = PerceptualMetrics {
        total_loss: f32::MAX,
        multi_res_stft_db: 99.0,
        erb_envelope_db: 99.0,
        timbre_cosine_sim: 0.0,
        envelope_correlation: 0.0,
        stereo_width_error: 1.0,
    };

    if use_scout {
        // Fast 2-probe scout (`[C4 Mid, Articulation/Chord]`) prunes non-competitive DSP topologies quickly
        let scout_probes: Vec<PreparedProbe> = if prepared.len() >= 5 {
            vec![prepared[1].clone(), prepared[4].clone()]
        } else {
            prepared.clone()
        };
        let core_probes: Vec<PreparedProbe> = if prepared.len() >= 5 {
            vec![
                prepared[0].clone(),
                prepared[1].clone(),
                prepared[4].clone(),
            ]
        } else {
            prepared.clone()
        };

        let scout_cfg = CompilerConfig {
            generations: 3,
            population: 8,
            polish_steps: 0,
        };
        let mut scouted: Vec<(TopologyKind, PatchSpec, PerceptualMetrics)> = candidates
            .into_iter()
            .map(|(kind, seed_patch)| {
                let (scout_patch, m) = optimize_topology(
                    kind,
                    &seed_patch,
                    &session.forensics,
                    session.sample_rate,
                    &analyzer,
                    &scout_probes,
                    scout_cfg,
                );
                (kind, scout_patch, m)
            })
            .collect();

        scouted.sort_by(|a, b| {
            a.2.total_loss
                .partial_cmp(&b.2.total_loss)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let leader_loss = scouted[0].2.total_loss;
        let rem_cma_cfg = CompilerConfig {
            generations: cfg.generations.saturating_sub(2).max(6),
            population: cfg.population,
            polish_steps: 0,
        };
        let full_polish_cfg = CompilerConfig {
            generations: 0,
            population: cfg.population,
            polish_steps: cfg.polish_steps,
        };

        for (idx, (kind, scout_patch, scout_m)) in scouted.into_iter().enumerate() {
            // Promote Top-1 plus Top-2 only if genuinely close (within 0.22 total loss of leader)
            let (fitted, metrics) =
                if idx == 0 || (idx == 1 && scout_m.total_loss <= leader_loss + 0.22) {
                    let (cma_patch, _) = optimize_topology(
                        kind,
                        &scout_patch,
                        &session.forensics,
                        session.sample_rate,
                        &analyzer,
                        &core_probes,
                        rem_cma_cfg,
                    );
                    // Run coordinate polish & final scoring across ALL 5 multi-octave/velocity probes
                    optimize_topology(
                        kind,
                        &cma_patch,
                        &session.forensics,
                        session.sample_rate,
                        &analyzer,
                        &prepared,
                        full_polish_cfg,
                    )
                } else {
                    (scout_patch, scout_m)
                };
            candidate_scores.push(CandidateScore {
                topology: kind.label().to_string(),
                train_loss: metrics.total_loss,
                train_stft_db: metrics.multi_res_stft_db,
                train_erb_db: metrics.erb_envelope_db,
            });
            if (idx == 0 || metrics.total_loss < best_metrics.total_loss) && (idx == 0 || idx == 1)
            {
                best_metrics = metrics;
                best_patch = Some(fitted);
                best_kind = kind;
            }
        }
    } else {
        for (kind, seed_patch) in candidates {
            let (fitted, metrics) = optimize_topology(
                kind,
                &seed_patch,
                &session.forensics,
                session.sample_rate,
                &analyzer,
                &prepared,
                cfg,
            );
            candidate_scores.push(CandidateScore {
                topology: kind.label().to_string(),
                train_loss: metrics.total_loss,
                train_stft_db: metrics.multi_res_stft_db,
                train_erb_db: metrics.erb_envelope_db,
            });
            if metrics.total_loss < best_metrics.total_loss {
                best_metrics = metrics;
                best_patch = Some(fitted);
                best_kind = kind;
            }
        }
    }

    let mut winner = best_patch.unwrap_or_else(simulacrum_core::SimulacrumEngine::default_patch);

    // 2. OUTER LOOP (Round 2): Residual Forensics Graph Mutation + Final Polish
    let mut mutations = Vec::new();
    mutate_from_residual_forensics(
        &mut winner,
        &session.forensics,
        session.sample_rate,
        &analyzer,
        &prepared,
        &mut mutations,
    );

    calibrate_master_gain(&mut winner, session.sample_rate, &prepared);
    let final_after_mut = evaluate_patch(&winner, session.sample_rate, &analyzer, &prepared);
    if final_after_mut.total_loss <= best_metrics.total_loss + 0.05 {
        best_metrics = final_after_mut;
    }

    // Only run post-mutation fine polish when `mutate_from_residual_forensics` actually modified the DSP graph
    if !mutations.is_empty() {
        let polish_cfg = CompilerConfig {
            generations: 4,
            population: 10,
            polish_steps: 1,
        };
        let (polished, polished_metrics) = optimize_topology(
            best_kind,
            &winner,
            &session.forensics,
            session.sample_rate,
            &analyzer,
            &prepared,
            polish_cfg,
        );
        if polished_metrics.total_loss < best_metrics.total_loss {
            winner = polished;
            best_metrics = polished_metrics;
        }
    }
    if session.forensics.distortion_index > 0.36 || session.forensics.chord_nonlinearity > 0.16 {
        fit_waveshaper_transfer_curve(
            &mut winner,
            &session.forensics,
            session.sample_rate,
            &analyzer,
            &prepared,
            &mut mutations,
        );
        let after_ws = evaluate_patch(&winner, session.sample_rate, &analyzer, &prepared);
        if after_ws.total_loss < best_metrics.total_loss {
            best_metrics = after_ws;
        }
    }
    calibrate_master_gain(&mut winner, session.sample_rate, &prepared);

    let report = CompilationReport {
        patch_name: patch_name.to_string(),
        chosen_topology: best_kind.label().to_string(),
        candidate_scores,
        residual_mutations_applied: mutations,
        final_train_metrics: best_metrics,
        compile_seconds: t0.elapsed().as_secs_f32(),
    };

    (winner, report)
}

/// Synthesizes a smooth 17-knot transfer curve over `s = x / (1 + |x|) in [-1, +1]`
/// parameterized by `hardness` (`1.0` = soft rational, `6.0` = hard diode/op-amp clip),
/// `neg_asym` (`-0.5..=0.5` negative-rail compression/expansion), and `fold` (`0.0..=0.6` wavefold).
pub fn synthesize_waveshaper_curve(
    hardness: f32,
    neg_asym: f32,
    fold: f32,
) -> [f32; WAVESHAPER_POINTS] {
    let mut curve = default_waveshaper_curve();
    let h = hardness.clamp(0.6, 8.0);
    let asym = neg_asym.clamp(-0.65, 0.65);
    let fld = fold.clamp(0.0, 0.75);

    for (k, slot) in curve.iter_mut().enumerate() {
        let s = -1.0 + (k as f32) * (2.0 / (WAVESHAPER_POINTS - 1) as f32);
        // Invert `s = x / (1 + |x|)` safely inside `[-0.96, +0.96]` so knots represent physical input amplitude
        let sc = s.clamp(-0.96, 0.96);
        let x = sc / (1.0 - sc.abs());
        let side_gain = if x < 0.0 {
            1.0 - asym
        } else {
            1.0 + asym * 0.5
        };
        let u = x * h * side_gain;
        let sat = u / (1.0 + u * u).sqrt();
        let folded = if fld > 1e-4 {
            sat - fld * (u * 0.65).sin() * (sat.abs().powi(2))
        } else {
            sat
        };
        *slot = folded.clamp(-1.15, 1.15);
    }
    curve
}

/// Symbolic Architect: chooses and warm-starts the top 3-4 distinct micro-synth architectures for the probed sound.
fn architect_propose_topologies(
    name: &str,
    category: &str,
    f: &ProbeForensics,
) -> Vec<(TopologyKind, PatchSpec)> {
    let mut list = Vec::new();

    let base_fx = MasterFxSpec {
        chorus_mix: if f.stereo_width > 0.08 {
            (f.stereo_width * 1.1).clamp(0.1, 0.75)
        } else {
            0.0
        },
        reverb_mix: if f.reverb_tail_ratio > 0.06 {
            (f.reverb_tail_ratio * 1.2).clamp(0.05, 0.45)
        } else {
            0.0
        },
        drive_mix: if f.chord_nonlinearity > 0.18 {
            0.35
        } else {
            0.0
        },
        drive_amount: if f.chord_nonlinearity > 0.18 {
            2.2
        } else {
            1.0
        },
        ..Default::default()
    };

    let seed_waveshaper = if f.distortion_index > 0.48 {
        WaveshaperSpec {
            mix: ((f.distortion_index - 0.35) * 1.1).clamp(0.15, 0.95),
            pre_gain: (1.5 + f.distortion_index * 12.0).clamp(1.5, 32.0),
            bias: (f.waveform_asymmetry * 0.45).clamp(-0.55, 0.55),
            pre_hpf_hz: 40.0,
            post_lpf_hz: 9500.0,
            per_voice: f.detected_voice_mode == VoiceMode::Polyphonic
                && f.chord_nonlinearity < 0.25,
            curve: synthesize_waveshaper_curve(
                1.8 + f.distortion_index * 2.2,
                f.waveform_asymmetry * 0.3,
                0.0,
            ),
        }
    } else {
        WaveshaperSpec::default()
    };

    // 1. Always include Extracted 2D Harmonic Wavetable + ZDF Filter (strongest general spectral prior)
    let wt_patch = PatchSpec {
        name: name.to_string(),
        category: category.to_string(),
        source_family_hint: TopologyKind::ExtractedWavetableZdf.label().to_string(),
        voice_mode: f.detected_voice_mode,
        glide_ms: f.estimated_glide_ms,
        master_gain: 0.5,
        amp_vel_sens: f.amp_vel_sens,
        accent_gain_boost: (f.accent_jump_score * 0.35).clamp(0.0, 0.8),
        generator: VoiceGeneratorSpec::Wavetable(WavetableSpec {
            frames: f.extracted_frames.clone(),
            frame_pos: if f.extracted_frames.len() > 1 {
                0.85
            } else {
                0.0
            },
            env_to_frame: if f.extracted_frames.len() > 1 {
                -0.80
            } else {
                0.0
            },
            unison_voices: if f.stereo_width > 0.18 && f.phase_determinism < 0.75 {
                3
            } else {
                1
            },
            unison_detune_cents: if f.phase_determinism < 0.75 {
                11.0
            } else {
                0.0
            },
            stereo_spread: (f.stereo_width * 1.4).clamp(0.0, 0.9),
            phase_reset: f.phase_determinism > 0.72,
        }),
        transient: TransientNoiseSpec::default(),
        filter: FilterSpec {
            topology: if f.detected_voice_mode == VoiceMode::MonoLegatoAcid {
                FilterTopology::AcidDiodeLadder
            } else {
                FilterTopology::ZdfSvf2Pole
            },
            cutoff_hz: (f.sustain_centroid_hz * 1.8).clamp(140.0, 14_000.0),
            resonance: 0.25,
            svf_morph: 0.0,
            drive: 1.15,
            keytrack: f.keytrack_slope.clamp(0.0, 1.0),
            env_mod_octaves: f.brightness_sweep_octaves.clamp(-1.0, 4.5),
            vel_mod_octaves: f.vel_brightness_octaves.clamp(0.0, 2.5),
            accent_sweep_octaves: (f.accent_jump_score * 0.9).clamp(0.0, 2.5),
            lfo_mod_octaves: f.extracted_lfo_filter_octaves,
        },
        amp_env: f.amp_adsr,
        mod_env: f.mod_adsr,
        lfo: f.extracted_lfo.clone(),
        waveshaper: seed_waveshaper,
        fx: base_fx,
        provenance: None,
    };
    list.push((TopologyKind::ExtractedWavetableZdf, wt_patch));

    // 2. If MonoLegato or strong Accent / Bass resonance -> MonoAcidDiode303
    if f.detected_voice_mode == VoiceMode::MonoLegatoAcid || f.accent_jump_score > 0.18 {
        let saw_pulse = if f.odd_even_ratio > 2.0 { 0.82 } else { 0.12 };
        let acid_patch = PatchSpec {
            name: name.to_string(),
            category: category.to_string(),
            source_family_hint: TopologyKind::MonoAcidDiode303.label().to_string(),
            voice_mode: VoiceMode::MonoLegatoAcid,
            glide_ms: f.estimated_glide_ms.max(35.0),
            master_gain: 0.55,
            amp_vel_sens: (f.amp_vel_sens * 0.5).clamp(0.0, 0.5),
            accent_gain_boost: (f.accent_jump_score * 0.55).clamp(0.15, 0.95),
            generator: VoiceGeneratorSpec::VirtualAnalog(VirtualAnalogSpec {
                osc1_saw_pulse: saw_pulse,
                osc1_pulse_width: 0.50,
                pwm_depth: f.extracted_pwm_depth,
                osc2_level: 0.0,
                osc2_shape: 0.0,
                osc2_semitones: 0.0,
                osc2_detune_cents: 0.0,
                sub_level: 0.0,
                unison_voices: 1,
                unison_detune_cents: 0.0,
                stereo_spread: 0.0,
                analog_drift_cents: 1.5,
                phase_reset: true,
            }),
            transient: TransientNoiseSpec::default(),
            filter: FilterSpec {
                topology: FilterTopology::AcidDiodeLadder,
                cutoff_hz: (f.sustain_centroid_hz * 0.95).clamp(90.0, 4500.0),
                resonance: 0.62,
                svf_morph: 0.0,
                drive: 1.65,
                keytrack: f.keytrack_slope.clamp(0.2, 1.0),
                env_mod_octaves: f.brightness_sweep_octaves.clamp(0.5, 4.5),
                vel_mod_octaves: f.vel_brightness_octaves.clamp(0.0, 1.5),
                accent_sweep_octaves: (f.accent_jump_score * 1.25).clamp(0.5, 3.0),
                lfo_mod_octaves: f.extracted_lfo_filter_octaves,
            },
            amp_env: AdsrSpec {
                attack_ms: f.amp_adsr.attack_ms.clamp(1.0, 15.0),
                decay_ms: f.amp_adsr.decay_ms.clamp(80.0, 1600.0),
                sustain: f.amp_adsr.sustain.clamp(0.0, 0.85),
                release_ms: f.amp_adsr.release_ms.clamp(12.0, 220.0),
                curve: 0.25,
            },
            mod_env: AdsrSpec {
                attack_ms: 1.5,
                decay_ms: f.mod_adsr.decay_ms.clamp(60.0, 1200.0),
                sustain: 0.0,
                release_ms: 40.0,
                curve: 0.22,
            },
            lfo: f.extracted_lfo.clone(),
            waveshaper: WaveshaperSpec {
                mix: if f.distortion_index > 0.35 {
                    (f.distortion_index * 0.95).clamp(0.25, 1.0)
                } else {
                    0.18
                },
                pre_gain: if f.distortion_index > 0.45 {
                    (2.0 + f.distortion_index * 18.0).clamp(2.0, 42.0)
                } else {
                    1.6
                },
                bias: (f.waveform_asymmetry * 0.5).clamp(-0.6, 0.6),
                pre_hpf_hz: 44.0,
                post_lpf_hz: 11_000.0,
                per_voice: false,
                curve: synthesize_waveshaper_curve(
                    1.6 + f.distortion_index * 2.5,
                    f.waveform_asymmetry * 0.35,
                    0.0,
                ),
            },
            fx: MasterFxSpec {
                drive_amount: 1.4,
                drive_asymmetry: 0.12,
                drive_mix: 0.15,
                chorus_mix: (f.stereo_width * 0.9).clamp(0.0, 0.5),
                ..base_fx
            },
            provenance: None,
        };
        list.push((TopologyKind::MonoAcidDiode303, acid_patch));
    }

    // 3. Polyphonic Analog Dual-Oscillator OB-Xf topology
    if f.detected_voice_mode == VoiceMode::Polyphonic {
        let saw_pulse = if f.odd_even_ratio > 2.1 { 0.78 } else { 0.18 };
        let ob_patch = PatchSpec {
            name: name.to_string(),
            category: category.to_string(),
            source_family_hint: TopologyKind::AnalogDualPolyOb.label().to_string(),
            voice_mode: VoiceMode::Polyphonic,
            glide_ms: 0.0,
            master_gain: 0.45,
            amp_vel_sens: f.amp_vel_sens,
            accent_gain_boost: 0.0,
            generator: VoiceGeneratorSpec::VirtualAnalog(VirtualAnalogSpec {
                osc1_saw_pulse: saw_pulse,
                osc1_pulse_width: 0.48,
                pwm_depth: if f.extracted_pwm_depth > 0.03 {
                    f.extracted_pwm_depth
                } else if f.phase_determinism < 0.7 {
                    0.12
                } else {
                    0.0
                },
                osc2_level: 0.75,
                osc2_shape: saw_pulse * 0.8,
                osc2_semitones: 0.0,
                osc2_detune_cents: 8.5,
                sub_level: 0.12,
                unison_voices: if f.stereo_width > 0.12 { 2 } else { 1 },
                unison_detune_cents: 10.0,
                stereo_spread: (f.stereo_width * 1.4).clamp(0.0, 0.85),
                analog_drift_cents: 4.0,
                phase_reset: f.phase_determinism > 0.8,
            }),
            transient: TransientNoiseSpec::default(),
            filter: FilterSpec {
                topology: FilterTopology::ZdfLadder4Pole,
                cutoff_hz: (f.sustain_centroid_hz * 1.35).clamp(120.0, 12_000.0),
                resonance: 0.28,
                svf_morph: 0.0,
                drive: 1.3,
                keytrack: f.keytrack_slope.clamp(0.0, 1.0),
                env_mod_octaves: f.brightness_sweep_octaves.clamp(-1.0, 4.5),
                vel_mod_octaves: f.vel_brightness_octaves.clamp(0.0, 2.5),
                accent_sweep_octaves: 0.0,
                lfo_mod_octaves: f.extracted_lfo_filter_octaves,
            },
            amp_env: f.amp_adsr,
            mod_env: f.mod_adsr,
            lfo: f.extracted_lfo.clone(),
            waveshaper: seed_waveshaper,
            fx: base_fx,
            provenance: None,
        };
        list.push((TopologyKind::AnalogDualPolyOb, ob_patch));
    }

    // 4. 4-Operator FM Topologies (Harmonic EP/Brass & Metallic/Bell)
    let fm_ep = build_fm_seed(name, category, f, base_fx, false);
    list.push((TopologyKind::Fm4OpHarmonicEp, fm_ep));

    if f.harmonicity_ratio < 0.88 || f.sustain_centroid_hz > 1400.0 || f.amp_adsr.sustain < 0.45 {
        let fm_bell = build_fm_seed(name, category, f, base_fx, true);
        list.push((TopologyKind::Fm4OpMetallicBell, fm_bell));
    }

    list
}

fn build_fm_seed(
    name: &str,
    category: &str,
    f: &ProbeForensics,
    base_fx: MasterFxSpec,
    metallic: bool,
) -> PatchSpec {
    let ratios = if metallic {
        [3.5, 1.0, 7.0, 1.0]
    } else if f.odd_even_ratio > 2.1 {
        [2.0, 1.0, 3.0, 1.0]
    } else {
        [14.0, 1.0, 2.0, 1.0]
    };

    PatchSpec {
        name: name.to_string(),
        category: category.to_string(),
        source_family_hint: if metallic {
            TopologyKind::Fm4OpMetallicBell.label().to_string()
        } else {
            TopologyKind::Fm4OpHarmonicEp.label().to_string()
        },
        voice_mode: f.detected_voice_mode,
        glide_ms: f.estimated_glide_ms,
        master_gain: 0.48,
        amp_vel_sens: f.amp_vel_sens,
        accent_gain_boost: 0.0,
        generator: VoiceGeneratorSpec::FmOperators(FmGroupSpec {
            ops: [
                // Op0 -> modulates Op1 (tine/bell transient modulator)
                FmOperatorSpec {
                    ratio: ratios[0],
                    detune_hz: 0.5,
                    level: 1.4,
                    carrier_mix: 0.0,
                    vel_sens: (f.vel_brightness_octaves * 0.6).clamp(0.2, 0.95),
                    key_rate_scale: 0.45,
                    env: AdsrSpec {
                        attack_ms: 1.2,
                        decay_ms: (f.mod_adsr.decay_ms * 0.55).clamp(30.0, 600.0),
                        sustain: 0.05,
                        release_ms: 80.0,
                        curve: 0.25,
                    },
                },
                // Op1 -> Carrier 1
                FmOperatorSpec {
                    ratio: ratios[1],
                    detune_hz: 0.0,
                    level: 1.0,
                    carrier_mix: 0.85,
                    vel_sens: f.amp_vel_sens,
                    key_rate_scale: 0.25,
                    env: f.amp_adsr,
                },
                // Op2 -> modulates Op3 (body warmth / brass bite modulator)
                FmOperatorSpec {
                    ratio: ratios[2],
                    detune_hz: -0.6,
                    level: 1.1,
                    carrier_mix: 0.0,
                    vel_sens: (f.vel_brightness_octaves * 0.5).clamp(0.1, 0.85),
                    key_rate_scale: 0.3,
                    env: f.mod_adsr,
                },
                // Op3 -> Carrier 2
                FmOperatorSpec {
                    ratio: ratios[3],
                    detune_hz: 0.8,
                    level: 0.95,
                    carrier_mix: 0.75,
                    vel_sens: f.amp_vel_sens,
                    key_rate_scale: 0.2,
                    env: f.amp_adsr,
                },
            ],
            feedback_op0: 0.45,
            // Dual 2-op parallel stacks (Alg 5 DX7 style): Op0->Op1 and Op2->Op3, plus slight Op0->Op2 cross
            routing_weights: [1.0, 0.15, 1.0, 0.0, 0.0, 0.0],
        }),
        transient: TransientNoiseSpec::default(),
        filter: FilterSpec {
            topology: FilterTopology::ZdfSvf2Pole,
            cutoff_hz: (f.sustain_centroid_hz * 2.8).clamp(400.0, 16_000.0),
            resonance: 0.12,
            svf_morph: 0.0,
            drive: 1.05,
            keytrack: 0.8,
            env_mod_octaves: f.brightness_sweep_octaves.clamp(0.0, 2.5),
            vel_mod_octaves: 0.5,
            accent_sweep_octaves: 0.0,
            lfo_mod_octaves: f.extracted_lfo_filter_octaves,
        },
        amp_env: f.amp_adsr,
        mod_env: f.mod_adsr,
        lfo: f.extracted_lfo.clone(),
        waveshaper: WaveshaperSpec::default(),
        fx: base_fx,
        provenance: None,
    }
}

/// Encodes/decodes the active ~18 continuous `[0.0, 1.0]` parameters of a specific `TopologyKind`.
struct ParamCodec {
    kind: TopologyKind,
    dim: usize,
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

#[inline]
fn inv_lerp(a: f32, b: f32, v: f32) -> f32 {
    ((v - a) / (b - a)).clamp(0.0, 1.0)
}

#[inline]
fn log_lerp(min_v: f32, max_v: f32, t: f32) -> f32 {
    min_v * (max_v / min_v).powf(t.clamp(0.0, 1.0))
}

#[inline]
fn inv_log_lerp(min_v: f32, max_v: f32, v: f32) -> f32 {
    let vc = v.clamp(min_v, max_v);
    ((vc / min_v).ln() / (max_v / min_v).ln()).clamp(0.0, 1.0)
}

impl ParamCodec {
    fn new(kind: TopologyKind) -> Self {
        let dim = match kind {
            TopologyKind::ExtractedWavetableZdf => 18,
            TopologyKind::MonoAcidDiode303 => 20,
            TopologyKind::AnalogDualPolyOb => 18,
            TopologyKind::Fm4OpHarmonicEp | TopologyKind::Fm4OpMetallicBell => 18,
        };
        Self { kind, dim }
    }

    fn encode(&self, p: &PatchSpec) -> Vec<f32> {
        let mut x = vec![0.5f32; self.dim];
        // Shared common slots 0..10 across all topologies:
        x[0] = inv_log_lerp(55.0, 16_000.0, p.filter.cutoff_hz);
        x[1] = inv_lerp(0.02, 0.94, p.filter.resonance);
        x[2] = inv_lerp(-1.5, 5.5, p.filter.env_mod_octaves);
        x[3] = inv_lerp(0.0, 1.1, p.filter.keytrack);
        x[4] = inv_log_lerp(0.6, 800.0, p.amp_env.attack_ms);
        x[5] = inv_log_lerp(20.0, 2800.0, p.amp_env.decay_ms);
        x[6] = inv_lerp(0.0, 1.0, p.amp_env.sustain);
        x[7] = inv_log_lerp(8.0, 2000.0, p.amp_env.release_ms);
        x[8] = inv_log_lerp(18.0, 2200.0, p.mod_env.decay_ms);
        x[9] = inv_lerp(0.0, 1.0, p.amp_vel_sens);
        x[10] = inv_lerp(0.0, 0.75, p.fx.chorus_mix);

        match (&self.kind, &p.generator) {
            (TopologyKind::ExtractedWavetableZdf, VoiceGeneratorSpec::Wavetable(wt)) => {
                x[11] = inv_lerp(0.0, 1.0, wt.frame_pos);
                x[12] = inv_lerp(-1.0, 1.0, wt.env_to_frame);
                x[13] = inv_lerp(0.0, 35.0, wt.unison_detune_cents);
                x[14] = inv_lerp(0.8, 5.5, p.filter.drive);
                x[15] = inv_lerp(0.0, 0.50, p.fx.reverb_mix);
                x[16] = inv_lerp(0.0, 1.0, p.waveshaper.mix);
                x[17] = inv_log_lerp(1.0, 48.0, p.waveshaper.pre_gain.max(1.0));
            }
            (TopologyKind::MonoAcidDiode303, VoiceGeneratorSpec::VirtualAnalog(va)) => {
                x[11] = inv_lerp(0.0, 1.0, va.osc1_saw_pulse);
                x[12] = inv_log_lerp(6.0, 180.0, p.glide_ms.max(6.0));
                x[13] = inv_lerp(0.0, 3.5, p.filter.accent_sweep_octaves);
                x[14] = inv_lerp(0.0, 1.0, p.accent_gain_boost);
                x[15] = inv_lerp(0.8, 7.5, p.filter.drive);
                x[16] = inv_lerp(0.0, 1.0, p.waveshaper.mix);
                x[17] = inv_log_lerp(1.0, 56.0, p.waveshaper.pre_gain.max(1.0));
                x[18] = inv_lerp(-0.65, 0.65, p.waveshaper.bias);
                x[19] = inv_log_lerp(1500.0, 18_000.0, p.waveshaper.post_lpf_hz);
            }
            (TopologyKind::AnalogDualPolyOb, VoiceGeneratorSpec::VirtualAnalog(va)) => {
                x[11] = inv_lerp(0.0, 1.0, va.osc1_saw_pulse);
                x[12] = inv_lerp(0.1, 0.9, va.osc1_pulse_width);
                x[13] = inv_lerp(0.0, 1.0, va.osc2_level);
                x[14] = inv_lerp(0.0, 30.0, va.osc2_detune_cents);
                x[15] = inv_lerp(0.0, 0.6, va.sub_level);
                x[16] = inv_lerp(0.8, 3.5, p.filter.drive);
                x[17] = inv_lerp(0.0, 0.45, p.fx.reverb_mix);
            }
            (
                TopologyKind::Fm4OpHarmonicEp | TopologyKind::Fm4OpMetallicBell,
                VoiceGeneratorSpec::FmOperators(fm),
            ) => {
                x[11] = inv_lerp(0.0, 6.5, fm.ops[0].level);
                x[12] = inv_lerp(0.0, 5.5, fm.ops[2].level);
                x[13] = inv_lerp(0.0, 2.2, fm.feedback_op0);
                x[14] = inv_log_lerp(15.0, 1800.0, fm.ops[0].env.decay_ms);
                x[15] = inv_lerp(0.0, 1.0, fm.ops[0].vel_sens);
                x[16] = inv_lerp(0.0, 1.0, fm.ops[3].carrier_mix);
                x[17] = inv_lerp(0.0, 0.45, p.fx.reverb_mix);
            }
            _ => {}
        }
        x
    }

    fn decode(&self, base: &PatchSpec, x: &[f32]) -> PatchSpec {
        let mut p = base.clone();
        p.filter.cutoff_hz = log_lerp(55.0, 16_000.0, x[0]);
        p.filter.resonance = lerp(0.02, 0.94, x[1]);
        p.filter.env_mod_octaves = lerp(-1.5, 5.5, x[2]);
        p.filter.keytrack = lerp(0.0, 1.1, x[3]);
        p.amp_env.attack_ms = log_lerp(0.6, 800.0, x[4]);
        p.amp_env.decay_ms = log_lerp(20.0, 2800.0, x[5]);
        p.amp_env.sustain = lerp(0.0, 1.0, x[6]);
        p.amp_env.release_ms = log_lerp(8.0, 2000.0, x[7]);
        p.mod_env.decay_ms = log_lerp(18.0, 2200.0, x[8]);
        p.mod_env.attack_ms = p.amp_env.attack_ms.min(40.0);
        p.mod_env.release_ms = p.amp_env.release_ms;
        p.amp_vel_sens = lerp(0.0, 1.0, x[9]);
        p.fx.chorus_mix = lerp(0.0, 0.75, x[10]);

        match (&self.kind, &mut p.generator) {
            (TopologyKind::ExtractedWavetableZdf, VoiceGeneratorSpec::Wavetable(wt)) => {
                wt.frame_pos = lerp(0.0, 1.0, x[11]);
                wt.env_to_frame = lerp(-1.0, 1.0, x[12]);
                wt.unison_detune_cents = lerp(0.0, 35.0, x[13]);
                p.filter.drive = lerp(0.8, 5.5, x[14]);
                p.fx.reverb_mix = lerp(0.0, 0.50, x[15]);
                p.waveshaper.mix = lerp(0.0, 1.0, x[16]);
                p.waveshaper.pre_gain = log_lerp(1.0, 48.0, x[17]);
            }
            (TopologyKind::MonoAcidDiode303, VoiceGeneratorSpec::VirtualAnalog(va)) => {
                va.osc1_saw_pulse = lerp(0.0, 1.0, x[11]);
                p.glide_ms = log_lerp(6.0, 180.0, x[12]);
                p.filter.accent_sweep_octaves = lerp(0.0, 3.5, x[13]);
                p.accent_gain_boost = lerp(0.0, 1.0, x[14]);
                p.filter.drive = lerp(0.8, 7.5, x[15]);
                p.waveshaper.mix = lerp(0.0, 1.0, x[16]);
                p.waveshaper.pre_gain = log_lerp(1.0, 56.0, x[17]);
                p.waveshaper.bias = lerp(-0.65, 0.65, x[18]);
                p.waveshaper.post_lpf_hz = log_lerp(1500.0, 18_000.0, x[19]);
                p.waveshaper.curve = synthesize_waveshaper_curve(
                    1.2 + (p.waveshaper.pre_gain.ln() * 0.85),
                    p.waveshaper.bias * 0.5,
                    0.0,
                );
            }
            (TopologyKind::AnalogDualPolyOb, VoiceGeneratorSpec::VirtualAnalog(va)) => {
                va.osc1_saw_pulse = lerp(0.0, 1.0, x[11]);
                va.osc1_pulse_width = lerp(0.1, 0.9, x[12]);
                va.osc2_level = lerp(0.0, 1.0, x[13]);
                va.osc2_detune_cents = lerp(0.0, 30.0, x[14]);
                va.sub_level = lerp(0.0, 0.6, x[15]);
                p.filter.drive = lerp(0.8, 3.5, x[16]);
                p.fx.reverb_mix = lerp(0.0, 0.45, x[17]);
            }
            (
                TopologyKind::Fm4OpHarmonicEp | TopologyKind::Fm4OpMetallicBell,
                VoiceGeneratorSpec::FmOperators(fm),
            ) => {
                fm.ops[0].level = lerp(0.0, 6.5, x[11]);
                fm.ops[2].level = lerp(0.0, 5.5, x[12]);
                fm.feedback_op0 = lerp(0.0, 2.2, x[13]);
                fm.ops[0].env.decay_ms = log_lerp(15.0, 1800.0, x[14]);
                fm.ops[2].env.decay_ms = p.mod_env.decay_ms;
                fm.ops[0].vel_sens = lerp(0.0, 1.0, x[15]);
                fm.ops[2].vel_sens = lerp(0.0, 1.0, x[15] * 0.85);
                fm.ops[3].carrier_mix = lerp(0.0, 1.0, x[16]);
                fm.ops[1].env = p.amp_env;
                fm.ops[3].env = p.amp_env;
                p.fx.reverb_mix = lerp(0.0, 0.45, x[17]);
            }
            _ => {}
        }
        p
    }
}

/// Parallel Separable CMA-ES (`SEP-CMA-ES`) + Coordinate Polish over `rayon`.
fn optimize_topology(
    kind: TopologyKind,
    seed_patch: &PatchSpec,
    _forensics: &ProbeForensics,
    sr: f32,
    analyzer: &PerceptualAnalyzer,
    probes: &[PreparedProbe],
    cfg: CompilerConfig,
) -> (PatchSpec, PerceptualMetrics) {
    let codec = ParamCodec::new(kind);
    let d = codec.dim;
    let mut mean = codec.encode(seed_patch);
    let mut diag_std = vec![0.18f32; d];
    let mut step_sigma = 1.0f32;

    let mut seed_calibrated = seed_patch.clone();
    calibrate_master_gain(&mut seed_calibrated, sr, probes);
    let mut best_metrics = evaluate_patch(&seed_calibrated, sr, analyzer, probes);
    let mut best_patch = seed_calibrated;
    let mut best_vec = mean.clone();

    let lambda = cfg.population.max(6);
    let mu = (lambda / 2).max(2);
    // Log-linear recombination weights for top `mu` individuals
    let mut weights: Vec<f32> = (0..mu)
        .map(|i| ((mu as f32 + 0.5).ln() - ((i + 1) as f32).ln()).max(0.01))
        .collect();
    let w_sum: f32 = weights.iter().sum();
    for w in &mut weights {
        *w /= w_sum;
    }

    let mut rng = Rng32::new(0xC0DE_CAFE ^ (kind as u32 * 0x9E37));

    for gen in 0..cfg.generations {
        // Sample `lambda` candidate vectors around `mean`
        let mut pop_vecs: Vec<Vec<f32>> = Vec::with_capacity(lambda);
        for k in 0..lambda {
            if gen == 0 && k == 0 {
                pop_vecs.push(mean.clone());
                continue;
            }
            let mut cand = Vec::with_capacity(d);
            for j in 0..d {
                // Box-Muller / Irwin-Hall smooth Gaussian sample
                let g = (rng.next_f32() + rng.next_f32() + rng.next_f32()) * 0.8165;
                let val = (mean[j] + step_sigma * diag_std[j] * g).clamp(0.0, 1.0);
                cand.push(val);
            }
            pop_vecs.push(cand);
        }

        // Evaluate entire generation concurrently across CPU cores via `rayon`!
        let mut evaluated: Vec<(Vec<f32>, PatchSpec, PerceptualMetrics)> = pop_vecs
            .into_par_iter()
            .map(|vec_x| {
                let mut p = codec.decode(seed_patch, &vec_x);
                let m = calibrate_and_evaluate_patch(&mut p, sr, analyzer, probes);
                (vec_x, p, m)
            })
            .collect();

        evaluated.sort_by(|a, b| {
            a.2.total_loss
                .partial_cmp(&b.2.total_loss)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        if evaluated[0].2.total_loss < best_metrics.total_loss {
            best_vec = evaluated[0].0.clone();
            best_patch = evaluated[0].1.clone();
            best_metrics = evaluated[0].2;
        }

        // Update mean & diagonal covariance (`SEP-CMA-ES` rank-mu update)
        let old_mean = mean.clone();
        for j in 0..d {
            let mut m_new = 0.0f32;
            for i in 0..mu {
                m_new += weights[i] * evaluated[i].0[j];
            }
            mean[j] = m_new.clamp(0.0, 1.0);

            let mut var_acc = 0.0f32;
            for i in 0..mu {
                let diff = (evaluated[i].0[j] - old_mean[j]) / step_sigma.max(0.05);
                var_acc += weights[i] * diff * diff;
            }
            let target_std = var_acc.sqrt().clamp(0.025, 0.35);
            diag_std[j] = 0.65 * diag_std[j] + 0.35 * target_std;
        }
        step_sigma *= 0.94;
    }

    // Parallel Coordinate Pattern Polish around `best_vec`
    let deltas = [0.06f32, 0.022f32];
    for &delta in deltas.iter().take(cfg.polish_steps) {
        let mut neighbors: Vec<Vec<f32>> = Vec::with_capacity(d * 2);
        for j in 0..d {
            let mut plus = best_vec.clone();
            plus[j] = (plus[j] + delta).clamp(0.0, 1.0);
            neighbors.push(plus);

            let mut minus = best_vec.clone();
            minus[j] = (minus[j] - delta).clamp(0.0, 1.0);
            neighbors.push(minus);
        }

        let results: Vec<(Vec<f32>, PatchSpec, PerceptualMetrics)> = neighbors
            .into_par_iter()
            .map(|vx| {
                let mut p = codec.decode(seed_patch, &vx);
                let m = calibrate_and_evaluate_patch(&mut p, sr, analyzer, probes);
                (vx, p, m)
            })
            .collect();

        for (vx, p, m) in results {
            if m.total_loss < best_metrics.total_loss {
                best_vec = vx;
                best_patch = p;
                best_metrics = m;
            }
        }
    }

    (best_patch, best_metrics)
}

/// Inspects spectral and transient residuals after Round 1 and mutates the DSP graph (`BodyEq`, `Transient`, `Stereo`).
fn mutate_from_residual_forensics(
    patch: &mut PatchSpec,
    forensics: &ProbeForensics,
    sr: f32,
    analyzer: &PerceptualAnalyzer,
    probes: &[PreparedProbe],
    mutations: &mut Vec<String>,
) {
    // Render mid-register C4 probe (index 1) and compare mean ERB spectrum against target
    let mid_probe = &probes[1.min(probes.len() - 1)];
    let oracle = SimulacrumNativeOracle::new(patch.clone());
    let Ok(cand_buf) = oracle.render(sr, mid_probe.total_frames, &mid_probe.events) else {
        return;
    };
    let cand_feat = analyzer.prepare_target(&cand_buf);
    let baseline = analyzer.compare(&mid_probe.target, &cand_buf);

    // 1. Measure Low (<220 Hz, bands 0..11), Mid (350..2200 Hz, bands 14..30), High (>3.5 kHz, bands 33..46) dB tilt residual
    let band_db_diff = |range: std::ops::Range<usize>| -> f32 {
        let mut diff = 0.0f32;
        let mut n = 0usize;
        for b in range {
            if b < NUM_ERB_BANDS {
                let t_db = 20.0 * (mid_probe.target.target_mean_erb(b) + 2.5e-4).log10();
                let c_db = 20.0 * (cand_feat.target_mean_erb(b) + 2.5e-4).log10();
                diff += t_db - c_db;
                n += 1;
            }
        }
        diff / (n.max(1) as f32)
    };

    let low_err = band_db_diff(2..11).clamp(-9.0, 9.0);
    let mid_err = band_db_diff(15..29).clamp(-9.0, 9.0);
    let high_err = band_db_diff(33..45).clamp(-9.0, 9.0);

    if low_err.abs() > 1.2 || mid_err.abs() > 1.2 || high_err.abs() > 1.2 {
        let mut trial = patch.clone();
        trial.fx.low_shelf_db = (low_err * 0.65).clamp(-8.0, 8.0);
        trial.fx.mid_peak_db = (mid_err * 0.55).clamp(-7.0, 7.0);
        trial.fx.mid_peak_hz = 1150.0;
        trial.fx.high_shelf_db = (high_err * 0.65).clamp(-8.0, 8.0);
        calibrate_master_gain(&mut trial, sr, probes);
        let m = evaluate_patch(&trial, sr, analyzer, probes);
        if m.total_loss < baseline.total_loss {
            *patch = trial;
            mutations.push(format!(
                "Inserted 3-band BodyEq (low {:+.1} dB, mid {:+.1} dB, high {:+.1} dB)",
                patch.fx.low_shelf_db, patch.fx.mid_peak_db, patch.fx.high_shelf_db
            ));
        }
    }

    // 2. Attack transient exciter mutation if target has strong sharp percussive attack
    if forensics.attack_transient_ratio > 2.2 {
        let current = evaluate_patch(patch, sr, analyzer, probes);
        let mut trial = patch.clone();
        trial.transient.attack_burst_level = 0.14;
        trial.transient.attack_burst_ms = 14.0;
        trial.transient.bandpass_hz = 2800.0;
        calibrate_master_gain(&mut trial, sr, analyzer_ref_probes(probes));
        let m = evaluate_patch(&trial, sr, analyzer, probes);
        if m.total_loss < current.total_loss {
            *patch = trial;
            mutations.push("Added parallel 14ms bandpass attack transient exciter".to_string());
        }
    }
}

#[inline]
fn analyzer_ref_probes(probes: &[PreparedProbe]) -> &[PreparedProbe] {
    probes
}

/// Parallel multi-family & knot-basis search over the 17-point `WaveshaperSpec` transfer curve.
/// Tests asymmetric diode/tube saturation, hard op-amp clipping, and wavefolding curves in parallel,
/// then refines individual symmetric/asymmetric spline basis knots if total perceptual loss improves.
fn fit_waveshaper_transfer_curve(
    patch: &mut PatchSpec,
    forensics: &ProbeForensics,
    sr: f32,
    analyzer: &PerceptualAnalyzer,
    probes: &[PreparedProbe],
    mutations: &mut Vec<String>,
) {
    // Fast 2-probe distortion evaluation subset (`[C4 Mid, Articulation/Chord]`), verified on all probes at end
    let ws_probes: Vec<PreparedProbe> = if probes.len() >= 5 {
        vec![probes[1].clone(), probes[4].clone()]
    } else {
        probes.to_vec()
    };
    let mut best_ws_metrics = evaluate_patch(patch, sr, analyzer, &ws_probes);
    let initial_ws_loss = best_ws_metrics.total_loss;

    // Stage A: Parallel grid over physical distortion transfer families (pre_gain × hardness × asymmetry × fold)
    let gains = [3.0f32, 10.0, 28.0];
    let hardnesses = [1.8f32, 4.8];
    let biases = [-0.30f32, 0.0, 0.35];
    let folds = [0.0f32, 0.28];
    let lpfs = [4200.0f32, 9500.0, 15_500.0];

    let mut candidates = Vec::new();
    for &g in &gains {
        for &h in &hardnesses {
            for &b in &biases {
                for &fld in &folds {
                    let lpf = if g > 15.0 { lpfs[1] } else { lpfs[2] };
                    let mut cand = patch.clone();
                    cand.waveshaper = WaveshaperSpec {
                        mix: if g > 6.0 { 0.92 } else { 0.65 },
                        pre_gain: g,
                        bias: b,
                        pre_hpf_hz: if forensics.detected_voice_mode == VoiceMode::MonoLegatoAcid {
                            45.0
                        } else {
                            28.0
                        },
                        post_lpf_hz: lpf,
                        per_voice: forensics.detected_voice_mode == VoiceMode::Polyphonic
                            && forensics.chord_nonlinearity < 0.22,
                        curve: synthesize_waveshaper_curve(h, b * 0.5, fld),
                    };
                    candidates.push(cand);
                }
            }
        }
    }

    let evaluated: Vec<(PatchSpec, PerceptualMetrics)> = candidates
        .into_par_iter()
        .map(|mut c| {
            let m = calibrate_and_evaluate_patch(&mut c, sr, analyzer, &ws_probes);
            (c, m)
        })
        .collect();

    let mut improved = false;
    let mut best_cand = patch.clone();
    for (c, m) in evaluated {
        if m.total_loss + 0.04 < best_ws_metrics.total_loss {
            best_cand = c;
            best_ws_metrics = m;
            improved = true;
        }
    }

    if !improved && best_cand.waveshaper.mix < 0.08 {
        return;
    }

    // Stage B: Direct knot-basis coordinate polish on the 17-point LUT + post_lpf_hz
    let centers = [2.0f32, 5.5, 10.5, 14.0];
    for step in [0.16f32, 0.07f32] {
        let mut knot_trials = Vec::new();
        for &center in &centers {
            for sign in [-1.0f32, 1.0f32] {
                let mut c = best_cand.clone();
                for (k, cell) in c
                    .waveshaper
                    .curve
                    .iter_mut()
                    .enumerate()
                    .take(WAVESHAPER_POINTS)
                {
                    let dist = (k as f32 - center) / 2.2;
                    let bump = (-0.5 * dist * dist).exp();
                    *cell = (*cell + sign * step * bump).clamp(-1.25, 1.25);
                }
                let mid = c.waveshaper.curve[8];
                for v in &mut c.waveshaper.curve {
                    *v -= mid * 0.5;
                }
                knot_trials.push(c);
            }
        }
        for &lpf in &lpfs {
            let mut c = best_cand.clone();
            c.waveshaper.post_lpf_hz = lpf;
            knot_trials.push(c);
        }

        let knot_eval: Vec<(PatchSpec, PerceptualMetrics)> = knot_trials
            .into_par_iter()
            .map(|mut c| {
                let m = calibrate_and_evaluate_patch(&mut c, sr, analyzer, &ws_probes);
                (c, m)
            })
            .collect();

        for (c, m) in knot_eval {
            if m.total_loss + 0.01 < best_ws_metrics.total_loss {
                best_cand = c;
                best_ws_metrics = m;
                improved = true;
            }
        }
    }

    if improved && best_ws_metrics.total_loss + 0.04 < initial_ws_loss {
        // Confirm improvement on the full 5-probe training set before committing
        let base_full = evaluate_patch(patch, sr, analyzer, probes);
        let cand_full = evaluate_patch(&best_cand, sr, analyzer, probes);
        if cand_full.total_loss + 0.02 < base_full.total_loss {
            *patch = best_cand;
            mutations.push(format!(
                "Fitted 17-knot NonlinearWaveshaper (drive {:.1}x, bias {:+.2}, mix {:.0}%, post-LPF {:.0} Hz)",
                patch.waveshaper.pre_gain,
                patch.waveshaper.bias,
                patch.waveshaper.mix * 100.0,
                patch.waveshaper.post_lpf_hz
            ));
        }
    }
}

/// Fused analytical RMS gain projection + multi-probe perceptual evaluation.
/// Reuses the calibrated reference probe render directly whenever `patch.fx.drive_mix < 1e-3`
/// (post-gain `MasterBus` is strictly linear), eliminating a redundant synth+STFT pass on every candidate.
fn calibrate_and_evaluate_patch(
    patch: &mut PatchSpec,
    sr: f32,
    analyzer: &PerceptualAnalyzer,
    probes: &[PreparedProbe],
) -> PerceptualMetrics {
    if probes.is_empty() {
        return PerceptualMetrics {
            total_loss: 999.0,
            multi_res_stft_db: 99.0,
            erb_envelope_db: 99.0,
            timbre_cosine_sim: 0.0,
            envelope_correlation: 0.0,
            stereo_width_error: 1.0,
        };
    }

    // When `probes` is `[C4, Chord]` (`len == 2`), `probes[0]` is C4; when `len >= 3`, `probes[1]` is C4.
    let ref_idx = usize::from(probes.len() >= 3);
    let ref_probe = &probes[ref_idx];

    patch.master_gain = 0.5;
    let Ok(mut ref_buf) = SimulacrumNativeOracle::new(patch.clone()).render(
        sr,
        ref_probe.total_frames,
        &ref_probe.events,
    ) else {
        return PerceptualMetrics {
            total_loss: 999.0,
            multi_res_stft_db: 99.0,
            erb_envelope_db: 99.0,
            timbre_cosine_sim: 0.0,
            envelope_correlation: 0.0,
            stereo_width_error: 1.0,
        };
    };

    let cand_rms = ref_buf.rms();
    if cand_rms > 1e-4 {
        let new_gain = (0.5 * (ref_probe.target_rms / cand_rms)).clamp(0.03, 3.2);
        patch.master_gain = new_gain;
        if patch.fx.drive_mix < 1e-3 {
            let scale = new_gain / 0.5;
            for x in &mut ref_buf.left {
                *x *= scale;
            }
            for x in &mut ref_buf.right {
                *x *= scale;
            }
        } else if let Ok(rerendered) = SimulacrumNativeOracle::new(patch.clone()).render(
            sr,
            ref_probe.total_frames,
            &ref_probe.events,
        ) {
            ref_buf = rerendered;
        }
    }
    let _ = ref_idx;

    let oracle = SimulacrumNativeOracle::new(patch.clone());
    let mut total_w = 0.0f32;
    let mut acc = PerceptualMetrics {
        total_loss: 0.0,
        multi_res_stft_db: 0.0,
        erb_envelope_db: 0.0,
        timbre_cosine_sim: 0.0,
        envelope_correlation: 0.0,
        stereo_width_error: 0.0,
    };

    for (idx, p) in probes.iter().enumerate() {
        let m = if idx == ref_idx {
            analyzer.compare(&p.target, &ref_buf)
        } else {
            let Ok(buf) = oracle.render(sr, p.total_frames, &p.events) else {
                return PerceptualMetrics {
                    total_loss: 999.0,
                    multi_res_stft_db: 99.0,
                    erb_envelope_db: 99.0,
                    timbre_cosine_sim: 0.0,
                    envelope_correlation: 0.0,
                    stereo_width_error: 1.0,
                };
            };
            analyzer.compare(&p.target, &buf)
        };
        acc.total_loss += m.total_loss * p.weight;
        acc.multi_res_stft_db += m.multi_res_stft_db * p.weight;
        acc.erb_envelope_db += m.erb_envelope_db * p.weight;
        acc.timbre_cosine_sim += m.timbre_cosine_sim * p.weight;
        acc.envelope_correlation += m.envelope_correlation * p.weight;
        acc.stereo_width_error += m.stereo_width_error * p.weight;
        total_w += p.weight;
    }

    let inv = 1.0 / total_w.max(1e-5);
    acc.total_loss *= inv;
    acc.multi_res_stft_db *= inv;
    acc.erb_envelope_db *= inv;
    acc.timbre_cosine_sim *= inv;
    acc.envelope_correlation *= inv;
    acc.stereo_width_error *= inv;
    acc
}

impl PrecomputedTarget {
    pub(crate) fn target_mean_erb(&self, band: usize) -> f32 {
        self.mean_erb_at(band)
    }
}

/// Analytically projects `patch.master_gain` so C4 mid-register RMS matches the target synth's loudness.
fn calibrate_master_gain(patch: &mut PatchSpec, sr: f32, probes: &[PreparedProbe]) {
    let ref_probe = &probes[1.min(probes.len() - 1)];
    patch.master_gain = 0.5;
    let oracle = SimulacrumNativeOracle::new(patch.clone());
    if let Ok(buf) = oracle.render(sr, ref_probe.total_frames, &ref_probe.events) {
        let cand_rms = buf.rms();
        if cand_rms > 1e-4 {
            patch.master_gain = (0.5 * (ref_probe.target_rms / cand_rms)).clamp(0.03, 3.2);
        }
    }
}

fn evaluate_patch(
    patch: &PatchSpec,
    sr: f32,
    analyzer: &PerceptualAnalyzer,
    probes: &[PreparedProbe],
) -> PerceptualMetrics {
    let oracle = SimulacrumNativeOracle::new(patch.clone());
    let mut total_w = 0.0f32;
    let mut acc = PerceptualMetrics {
        total_loss: 0.0,
        multi_res_stft_db: 0.0,
        erb_envelope_db: 0.0,
        timbre_cosine_sim: 0.0,
        envelope_correlation: 0.0,
        stereo_width_error: 0.0,
    };

    for p in probes {
        let Ok(buf) = oracle.render(sr, p.total_frames, &p.events) else {
            return PerceptualMetrics {
                total_loss: 999.0,
                multi_res_stft_db: 99.0,
                erb_envelope_db: 99.0,
                timbre_cosine_sim: 0.0,
                envelope_correlation: 0.0,
                stereo_width_error: 1.0,
            };
        };
        let m = analyzer.compare(&p.target, &buf);
        acc.total_loss += m.total_loss * p.weight;
        acc.multi_res_stft_db += m.multi_res_stft_db * p.weight;
        acc.erb_envelope_db += m.erb_envelope_db * p.weight;
        acc.timbre_cosine_sim += m.timbre_cosine_sim * p.weight;
        acc.envelope_correlation += m.envelope_correlation * p.weight;
        acc.stereo_width_error += m.stereo_width_error * p.weight;
        total_w += p.weight;
    }

    let inv = 1.0 / total_w.max(1e-5);
    acc.total_loss *= inv;
    acc.multi_res_stft_db *= inv;
    acc.erb_envelope_db *= inv;
    acc.timbre_cosine_sim *= inv;
    acc.envelope_correlation *= inv;
    acc.stereo_width_error *= inv;
    acc
}
