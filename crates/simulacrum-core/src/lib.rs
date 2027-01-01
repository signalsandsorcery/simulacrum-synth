//! `simulacrum-core`: Composable, zero-allocation Rust synthesizer engine for inverse-compiled `PatchSpec` presets.
//!
//! Every preset specifies its own tailored voice and FX topology (`Wavetable`, `VirtualAnalog`, `FmOperators`,
//! or `HybridWtVa`, routed through nonlinear ZDF `SVF` / `Ladder` / `AcidDiode` filters and a stereo master bus).
#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod dsp;
pub mod engine;
pub mod math;
pub mod patch;
pub mod taxonomy;

pub use dsp::{clamp_sample_rate, TuningTable, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE};
pub use engine::{MacroState, SimulacrumEngine, MAX_VOICES};
pub use patch::{
    default_waveshaper_curve, AdsrSpec, FilterSpec, FilterTopology, FmGroupSpec, FmOperatorSpec,
    HarmonicFrame, LfoSpec, MasterFxSpec, PatchSpec, TransientNoiseSpec, VirtualAnalogSpec,
    VoiceGeneratorSpec, VoiceMode, WaveshaperSpec, WavetableSpec, WAVESHAPER_POINTS,
};
pub use taxonomy::{
    canonicalize_synth_id, compute_obfuscated_preset_id, compute_patch_signature_sha256,
    compute_source_preset_sha256, compute_synth_id_hash, hex_encode,
    match_metadata_to_sands_category, sanitize_public_patch_name, PatchProvenance, RegisterRange,
    SandsPresetCategory, Sha256, ALL_SANDS_CATEGORIES,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dsp::{NonlinearWaveshaper, PreparedFilter, PreparedWaveshaper, VoiceFilter};

    #[test]
    fn default_patch_renders_clean_finite_audio() {
        let mut engine = SimulacrumEngine::new(48_000.0);
        engine.midi_event(0x90, 60, 100);
        let mut l = [0.0f32; 512];
        let mut r = [0.0f32; 512];
        engine.process_block(&mut l, &mut r);
        let energy: f32 = l.iter().zip(r.iter()).map(|(a, b)| a * a + b * b).sum();
        assert!(energy > 0.1, "expected audible energy, got {energy}");
        assert!(l.iter().all(|x| x.is_finite()));
        assert!(r.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn mono_acid_legato_glides_without_silence_gap() {
        let mut patch = SimulacrumEngine::default_patch();
        patch.voice_mode = VoiceMode::MonoLegatoAcid;
        patch.glide_ms = 55.0;
        patch.filter.topology = FilterTopology::AcidDiodeLadder;
        patch.filter.accent_sweep_octaves = 2.0;

        let mut engine = SimulacrumEngine::new(48_000.0);
        engine.load_patch(patch);
        engine.midi_event(0x90, 36, 90);
        let mut l = [0.0f32; 1024];
        let mut r = [0.0f32; 1024];
        engine.process_block(&mut l, &mut r);
        // Overlapping accented note -> legato slide + accent surge
        engine.midi_event(0x90, 48, 120);
        engine.process_block(&mut l, &mut r);
        engine.midi_event(0x80, 36, 0);
        engine.process_block(&mut l, &mut r);
        let rms = (l.iter().map(|x| x * x).sum::<f32>() / l.len() as f32).sqrt();
        assert!(rms > 0.05 && rms.is_finite());
    }

    #[test]
    fn learnable_waveshaper_and_legacy_json_roundtrip() {
        // Legacy PatchSpec JSON without `waveshaper` or `tempo_sync` must deserialize cleanly
        let legacy_json = include_str!("../../../patches/04_fm_crystal_tines_ep.json");
        let mut engine = SimulacrumEngine::new(48_000.0);
        engine
            .load_patch_bytes(legacy_json.as_bytes())
            .expect("legacy patch loads");
        assert_eq!(engine.patch().waveshaper.mix, 0.0);

        // High-drive asymmetric 17-knot waveshaper generates finite saturated output without DC drift
        let mut patch = SimulacrumEngine::default_patch();
        patch.waveshaper.mix = 1.0;
        patch.waveshaper.pre_gain = 24.0;
        patch.waveshaper.bias = 0.35;
        patch.waveshaper.curve[0] = -0.75;
        patch.waveshaper.curve[16] = 0.95;

        engine.load_patch(patch);
        engine.midi_event(0x90, 36, 120);
        let mut l = [0.0f32; 2048];
        let mut r = [0.0f32; 2048];
        engine.process_block(&mut l, &mut r);
        assert!(l.iter().all(|x| x.is_finite() && x.abs() <= 1.05));
        let dc_mean = l[1024..].iter().sum::<f32>() / 1024.0;
        assert!(
            dc_mean.abs() < 0.12,
            "DC blocker keeps offset bounded: {dc_mean}"
        );
    }

    #[test]
    fn extended_sample_rates_from_4khz_to_768khz_and_set_sample_rate() {
        for &sr in &[
            4_000.0, 8_000.0, 11_025.0, 22_050.0, 37_800.0, 44_056.0, 44_100.0, 47_952.0, 48_000.0,
            48_048.0, 88_200.0, 96_000.0, 176_400.0, 192_000.0, 352_800.0, 384_000.0, 768_000.0,
        ] {
            let mut engine = SimulacrumEngine::new(sr);
            assert!((engine.sample_rate() - sr).abs() < 1e-3);
            let mut patch = SimulacrumEngine::default_patch();
            patch.transient.attack_burst_level = 0.35;
            patch.transient.bandpass_hz = 6_000.0;
            patch.fx.low_shelf_db = 6.0;
            patch.fx.reverb_mix = 0.25;
            engine.load_patch(patch);
            engine.midi_event(0x90, 60, 110);

            let frames = ((sr * 0.025) as usize).max(64);
            let mut l = vec![0.0f32; frames];
            let mut r = vec![0.0f32; frames];
            engine.process_block(&mut l, &mut r);
            assert!(l.iter().all(|x| x.is_finite()), "non-finite L at {sr} Hz");
            assert!(r.iter().all(|x| x.is_finite()), "non-finite R at {sr} Hz");
            let rms = (l.iter().map(|x| x * x).sum::<f32>() / frames as f32).sqrt();
            assert!(
                rms > 0.01,
                "expected audible output at {sr} Hz, got rms={rms}"
            );
        }

        // Dynamic sample-rate switch preserves loaded patch
        let mut engine = SimulacrumEngine::new(48_000.0);
        let mut patch = SimulacrumEngine::default_patch();
        patch.name = "DXD Rate Switch".to_string();
        engine.load_patch(patch);
        engine.set_sample_rate(352_800.0);
        assert_eq!(engine.sample_rate(), 352_800.0);
        assert_eq!(engine.patch().name, "DXD Rate Switch");
        engine.midi_event(0x90, 69, 100);
        let mut l = [0.0f32; 1024];
        let mut r = [0.0f32; 1024];
        engine.process_block(&mut l, &mut r);
        assert!(l.iter().any(|&x| x.abs() > 0.01));
    }

    #[test]
    fn high_rate_f64_biquad_low_shelf_has_no_pole_quantization() {
        let mut bq = dsp::Biquad::default();
        bq.set_low_shelf(384_000.0, 30.0, 6.0);
        let sr = 384_000.0f64;
        let frames = 192_000usize; // 0.5 s -> 15 cycles of 30 Hz
        let mut peak = 0.0f32;
        for n in 0..frames {
            let x = (std::f64::consts::TAU * 30.0 * (n as f64) / sr).sin() as f32;
            let (y, _) = bq.tick_stereo(x, x);
            assert!(y.is_finite());
            if n > frames / 2 {
                peak = peak.max(y.abs());
            }
        }
        // At 30 Hz corner, a +6 dB shelf gives ~+3 dB (~1.41x) gain
        assert!(
            (1.30..=1.55).contains(&peak),
            "expected ~1.41x 30 Hz shelf gain at 384 kHz, got {peak}"
        );
    }

    #[test]
    fn mpe_per_channel_pitchbend_microtonal_tuning_and_deterministic_reseed() {
        let mut engine = SimulacrumEngine::with_seed(48_000.0, 42);
        // Pure sine wavetable patch with bypass filter so frequency measurement via zero crossings is exact
        let mut patch = SimulacrumEngine::default_patch();
        patch.generator = VoiceGeneratorSpec::Wavetable(WavetableSpec {
            frames: alloc::vec![HarmonicFrame {
                magnitudes: alloc::vec![1.0],
                phases: alloc::vec![],
            }],
            frame_pos: 0.0,
            env_to_frame: 0.0,
            unison_voices: 1,
            unison_detune_cents: 0.0,
            stereo_spread: 0.0,
            phase_reset: true,
        });
        patch.filter.topology = FilterTopology::Bypass;
        patch.amp_env.attack_ms = 0.5;
        engine.load_patch(patch);

        // 1. Microtonal 432 Hz concert pitch + Just Intonation major third (+386.31 cents on key 64 vs 400 cents)
        let ji = TuningTable::from_scale_cents(
            432.0,
            69,
            &[
                0.0, 111.73, 203.91, 315.64, 386.31, 498.04, 590.22, 701.96, 813.69, 884.36,
                996.09, 1088.27,
            ],
            1200.0,
        );
        engine.set_tuning_table(ji);
        engine.midi_event(0x90, 69, 127); // A4 = 432 Hz
        let mut l = alloc::vec![0.0f32; 24_000]; // 0.5 s -> 216 cycles of 432 Hz
        let mut r = alloc::vec![0.0f32; 24_000];
        engine.process_block(&mut l, &mut r);
        let mut crossings = 0usize;
        for i in 1..l.len() {
            if l[i - 1] <= 0.0 && l[i] > 0.0 {
                crossings += 1;
            }
        }
        assert!(
            (215..=217).contains(&crossings),
            "expected ~216 cycles at 432 Hz A4, got {crossings}"
        );

        // 2. MPE per-channel independent pitchbend:
        // Channel 1 holds A4 (440 Hz, 0 bend), Channel 2 holds A4 bent up +12 st (880 Hz) with +/-48 st range
        engine.set_tuning_table(TuningTable::equal_temperament(440.0));
        engine.set_mpe_mode(true, 48.0);
        engine.all_sound_off();

        engine.midi_event(0x91, 69, 100); // Ch 1: 440 Hz
        engine.midi_event(0x92, 69, 100); // Ch 2: starts at 440 Hz
                                          // Pitchbend on Ch 2: +12 / 48 = +0.25 -> raw = 8192 + 2048 = 10240 (lsb = 0, msb = 80)
        engine.midi_event(0xE2, 0, 80);
        // Channel pressure & CC74 slide on Ch 2
        engine.midi_event(0xD2, 110, 0);
        engine.midi_event(0xB2, 74, 120);
        engine.process_block(&mut l[..2048], &mut r[..2048]);
        assert!(l[..2048].iter().all(|x| x.is_finite()));

        // Release ONLY Ch 2 -> Ch 1 remains sounding unbent at 440 Hz!
        engine.midi_event(0x82, 69, 0);
        engine.process_block(&mut l[..12_000], &mut r[..12_000]); // let Ch 2 release finish
        engine.process_block(&mut l, &mut r); // measure Ch 1 over 0.5 s = 220 cycles of 440 Hz
        let mut ch1_crossings = 0usize;
        for i in 1..l.len() {
            if l[i - 1] <= 0.0 && l[i] > 0.0 {
                ch1_crossings += 1;
            }
        }
        assert!(
            (219..=221).contains(&ch1_crossings),
            "Ch 1 must stay unbent at 440 Hz (~220 cycles) while Ch 2 bent +12 st, got {ch1_crossings}"
        );

        // 3. Deterministic `reseed` reproduces bit-identical noise/drift buffers
        let mut noisy = SimulacrumEngine::default_patch();
        noisy.transient.sustain_noise_level = 0.4;
        engine.set_mpe_mode(false, 2.0);
        engine.load_patch(noisy);

        engine.reseed(0xCAFE_BABE);
        engine.midi_event(0x90, 60, 100);
        let mut pass1 = [0.0f32; 256];
        let mut pass1_r = [0.0f32; 256];
        engine.process_block(&mut pass1, &mut pass1_r);

        engine.reseed(0xCAFE_BABE);
        engine.midi_event(0x90, 60, 100);
        let mut pass2 = [0.0f32; 256];
        let mut pass2_r = [0.0f32; 256];
        engine.process_block(&mut pass2, &mut pass2_r);
        assert_eq!(pass1, pass2, "reseed must yield bit-exact replay");
    }

    /// A test tone for the two sides, not the same and not in step.
    fn two_sides(n: usize) -> (Vec<f32>, Vec<f32>) {
        let tone = |step: f32| (0..n).map(|i| (i as f32 * step).sin() * 0.7).collect();
        (tone(0.021), tone(0.034))
    }

    #[test]
    fn a_stereo_filter_is_two_separate_filters() {
        for topology in [
            FilterTopology::ZdfSvf2Pole,
            FilterTopology::ZdfLadder4Pole,
            FilterTopology::AcidDiodeLadder,
        ] {
            let mut spec = SimulacrumEngine::default_patch().filter;
            spec.topology = topology;
            let prep = PreparedFilter::new(48_000.0, &spec);
            let (left, mut right) = two_sides(4_000);
            let mut alone = VoiceFilter::new(48_000.0);
            let want_l: Vec<f32> = (left.iter())
                .map(|x| alone.process_prepared(*x, 900.0, &prep))
                .collect();
            // Now and then the right side's input is the left side's output, or the left side's input.
            for i in (0..right.len()).step_by(7) {
                right[i] = want_l[i];
            }
            for i in (3..right.len()).step_by(7) {
                right[i] = left[i];
            }
            let mut alone = VoiceFilter::new(48_000.0);
            let (mut fl, mut fr) = (alone, alone);
            for i in 0..left.len() {
                let want_r = alone.process_prepared(right[i], 900.0, &prep);
                let got = VoiceFilter::process_stereo_prepared(
                    &mut fl, &mut fr, left[i], right[i], 900.0, &prep,
                );
                assert_eq!(got, (want_l[i], want_r), "{topology:?}, sample {i}");
            }
        }
    }

    #[test]
    fn a_stereo_shaper_is_two_separate_shapers() {
        let spec = WaveshaperSpec {
            mix: 0.8,
            pre_gain: 3.0,
            ..Default::default()
        };
        let prep = PreparedWaveshaper::new(48_000.0, &spec);
        let (left, mut right) = two_sides(4_000);
        for i in (0..right.len()).step_by(7) {
            right[i] = left[i];
        }
        let new = || NonlinearWaveshaper::new(48_000.0);
        let (mut al, mut ar, mut sl, mut sr) = (new(), new(), new(), new());
        for i in 0..left.len() {
            let want = (
                al.process_prepared(left[i], &prep),
                ar.process_prepared(right[i], &prep),
            );
            let got = NonlinearWaveshaper::process_stereo_prepared(
                &mut sl, &mut sr, left[i], right[i], &prep,
            );
            assert_eq!(got, want, "sample {i}");
        }
    }

    #[test]
    fn a_mono_sound_is_the_same_on_both_sides() {
        let mut patch = SimulacrumEngine::default_patch();
        if let VoiceGeneratorSpec::VirtualAnalog(va) = &mut patch.generator {
            va.unison_voices = 1;
        }
        let mut engine = SimulacrumEngine::new(48_000.0);
        engine.load_patch(patch);
        for note in [36, 48, 55] {
            engine.midi_event(0x90, note, 100);
        }
        for block in 0..400 {
            if block == 300 {
                engine.all_notes_off();
            }
            let (mut l, mut r) = ([0.0f32; 256], [0.0f32; 256]);
            engine.process_block(&mut l, &mut r);
            assert_eq!(l, r, "block {block}");
        }
    }
}
