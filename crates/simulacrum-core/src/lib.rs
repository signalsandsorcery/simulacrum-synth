//! `simulacrum-core`: Composable, zero-allocation Rust synthesizer engine for inverse-compiled `PatchSpec` presets.
//!
//! Every preset specifies its own tailored voice and FX topology (`Wavetable`, `VirtualAnalog`, `FmOperators`,
//! or `HybridWtVa`, routed through nonlinear ZDF `SVF` / `Ladder` / `AcidDiode` filters and a stereo master bus).
#![forbid(unsafe_code)]

pub mod dsp;
pub mod engine;
pub mod patch;
pub mod taxonomy;

pub use dsp::{clamp_sample_rate, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE};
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
        assert!(dc_mean.abs() < 0.12, "DC blocker keeps offset bounded: {dc_mean}");
    }

    #[test]
    fn extended_sample_rates_from_4khz_to_768khz_and_set_sample_rate() {
        for &sr in &[
            4_000.0, 8_000.0, 11_025.0, 22_050.0, 37_800.0, 44_056.0, 44_100.0, 47_952.0,
            48_000.0, 48_048.0, 88_200.0, 96_000.0, 176_400.0, 192_000.0, 352_800.0, 384_000.0,
            768_000.0,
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
            assert!(rms > 0.01, "expected audible output at {sr} Hz, got rms={rms}");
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
}
