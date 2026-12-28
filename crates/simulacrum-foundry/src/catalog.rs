//! Signals & Sorcery Patch Foundry Catalog:
//! - Hybrid Metadata + Acoustic Forensics Mapper -> 24 `OFFICIAL_PRESET_CATEGORIES` + 44 `-Low`/`-Hi` Desktop Buckets + Web `InstrumentType` Role
//! - Two-Tier Deduplication Ledger (`source_sha256` pre-probe fast skip + `afp1` deterministic acoustic fingerprint post-probe skip)
//! - Same-Name Collision Disambiguator (`"Reese"` vs `"Reese (Pack B)"` / `"Reese (2)"`)
//! - Automated Held-Out Sequence QA Gate & Dual S&S Manifest Writer (`preset-manifest.json` + `desktop-category-manifest.json`)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use simulacrum_core::{
    canonicalize_synth_id, compute_obfuscated_preset_id, compute_patch_signature_sha256,
    compute_source_preset_sha256, compute_synth_id_hash, hex_encode,
    match_metadata_to_sands_category, sanitize_public_patch_name, PatchProvenance, PatchSpec,
    RegisterRange, SandsPresetCategory, Sha256, VoiceMode,
};

use crate::compiler::{compile_patch_from_probes, CompilerConfig};
use crate::loss::{PerceptualAnalyzer, PerceptualMetrics, NUM_ERB_BANDS};
use crate::oracle::{SimulacrumNativeOracle, TargetOracle};
use crate::probe::{run_active_probes, ProbeForensics, ProbeSession};
use crate::sequences::{
    acid_bassline_sequence, expressive_keys_phrase, poly_chord_progression, MusicalSequence,
};

/// Maps raw preset metadata + quantitative `ProbeForensics` to one of the 24 official S&S preset categories.
pub fn classify_sands_category(
    raw_category: &str,
    folder_hint: &str,
    patch_name: &str,
    forensics: &ProbeForensics,
) -> SandsPresetCategory {
    if let Some(meta_cat) = match_metadata_to_sands_category(raw_category, folder_hint, patch_name) {
        return meta_cat;
    }

    // Acoustic fallback when external preset has generic/missing metadata ("Polysynth", "User", "Init", "Acid", etc.)
    let raw_lower = format!("{} {} {}", raw_category, folder_hint, patch_name).to_ascii_lowercase();
    if raw_lower.contains("acid") {
        // Acid 303 patches: sub/low-mid acid lines -> Basses; screaming mid-high distorted acid -> Synths (Lead)
        return if forensics.sustain_centroid_hz > 1050.0 || forensics.distortion_index > 0.72 {
            SandsPresetCategory::Synths
        } else {
            SandsPresetCategory::Basses
        };
    }

    // 1. Monophonic low-centroid patches -> Basses (or 808s if sine-like decaying boom)
    if forensics.detected_voice_mode != VoiceMode::Polyphonic
        && forensics.sustain_centroid_hz < 520.0
    {
        if forensics.harmonicity_ratio > 0.92
            && forensics.sustain_centroid_hz < 180.0
            && forensics.amp_adsr.sustain < 0.25
        {
            return SandsPresetCategory::Eights08s;
        }
        return SandsPresetCategory::Basses;
    }

    // 2. Slow-attack sustained textures -> Pads / Atmospheres / Drones
    if forensics.amp_adsr.attack_ms > 95.0 && forensics.amp_adsr.sustain > 0.45 {
        if forensics.sustain_centroid_hz < 280.0 {
            return SandsPresetCategory::Drones;
        }
        if forensics.harmonicity_ratio < 0.55 || forensics.reverb_tail_ratio > 0.28 {
            return SandsPresetCategory::Atmospheres;
        }
        return SandsPresetCategory::Pads;
    }

    // 3. Percussive / decaying plucks, bells, mallets, & drums (low sustain)
    if forensics.amp_adsr.sustain < 0.30 && forensics.amp_adsr.attack_ms < 25.0 {
        if forensics.amp_adsr.decay_ms < 110.0 && forensics.harmonicity_ratio < 0.35 {
            return SandsPresetCategory::Percussion;
        }
        if forensics.harmonicity_ratio < 0.68 && forensics.sustain_centroid_hz > 900.0 {
            return SandsPresetCategory::Bells;
        }
        if forensics.sustain_centroid_hz < 950.0 && forensics.odd_even_ratio < 1.2 {
            return SandsPresetCategory::Mallets;
        }
        return SandsPresetCategory::Plucks;
    }

    // 4. Medium-attack brassy filter swell on polyphonic voices -> Brass
    if forensics.detected_voice_mode == VoiceMode::Polyphonic
        && (18.0..=110.0).contains(&forensics.amp_adsr.attack_ms)
        && forensics.brightness_sweep_octaves > 0.65
    {
        return SandsPresetCategory::Brass;
    }

    // 5. Polyphonic harmonic mid-decay -> Keys; otherwise general Synths
    if forensics.detected_voice_mode == VoiceMode::Polyphonic
        && forensics.amp_adsr.sustain < 0.72
        && forensics.stereo_width < 0.25
    {
        return SandsPresetCategory::Keys;
    }

    SandsPresetCategory::Synths
}

/// Auto-detects `-Low` and/or `-Hi` register suitability matching Studio's 44-bucket `EnginePresetService`
/// (`note-range-analyzer.ts` `ROLE_CUTOFFS` + `NON_SPLIT_ROLES`) from the active multi-octave probes `[C2, C3, C4, C5]`.
pub fn detect_register_eligibility(
    category: SandsPresetCategory,
    forensics: &ProbeForensics,
) -> Vec<RegisterRange> {
    if !category.is_split_by_range() {
        return Vec::new();
    }

    let rms = forensics.register_rms; // [C2=36, C3=48, C4=60, C5=72]
    let harm = forensics.register_harmonicity;
    let peak_rms = rms
        .iter()
        .copied()
        .fold(0.0f32, f32::max)
        .max(1e-5);

    let cutoff = category.midi_cutoff();
    // Aggregate representative Low (< cutoff) and Hi (>= cutoff) probe energy & harmonicity
    let (low_rms, hi_rms, low_harm, hi_harm) = if cutoff <= 42 {
        // Basses (cutoff 41 = F2): C2 (36) is Low; C3 (48) & C4 (60) represent Basses-Hi
        (
            rms[0],
            rms[1].max(rms[2] * 0.8),
            harm[0],
            0.6 * harm[1] + 0.4 * harm[2],
        )
    } else if cutoff <= 50 {
        // Drones (cutoff 48 = C3)
        (rms[0], rms[1].max(rms[2]), harm[0], harm[1].max(harm[2]))
    } else if cutoff >= 70 {
        // Bells / Mallets (cutoff 72 = C5): C3/C4 are Low; C5 is Hi
        (
            rms[1].max(rms[2]),
            rms[3],
            0.5 * (harm[1] + harm[2]),
            harm[3],
        )
    } else if cutoff >= 65 {
        // Pads (cutoff 66 = F#4): C3/C4 are Low; C4/C5 are Hi
        (
            0.5 * (rms[1] + rms[2]),
            0.4 * rms[2] + 0.6 * rms[3],
            0.5 * (harm[1] + harm[2]),
            0.5 * (harm[2] + harm[3]),
        )
    } else {
        // Standard C4 (60) cutoff: C2/C3 are Low; C4/C5 are Hi
        (
            0.4 * rms[0] + 0.6 * rms[1],
            0.6 * rms[2] + 0.4 * rms[3],
            0.4 * harm[0] + 0.6 * harm[1],
            0.6 * harm[2] + 0.4 * harm[3],
        )
    };

    let mut low_ok = low_rms >= 0.20 * peak_rms && low_rms >= 1e-4;
    let mut hi_ok = hi_rms >= 0.20 * peak_rms && hi_rms >= 1e-4;

    // Bass-specific register refinement: very bright/highpassed acid/slap basses without C2 weight stay in Basses-Hi,
    // while ultra-dark sub-only basses (`centroid < 155 Hz` with weak upper harmonics) stay in Basses-Low.
    if category == SandsPresetCategory::Basses {
        if forensics.sustain_centroid_hz > 2200.0 && rms[0] < 0.55 * rms[1] {
            low_ok = false;
        }
        if forensics.sustain_centroid_hz < 155.0 && forensics.brightness_sweep_octaves < 0.35 {
            hi_ok = false;
        }
    }

    // If a clean tonal patch collapses into severe aliasing/noise in C5, exclude Hi
    if !matches!(
        category,
        SandsPresetCategory::FX
            | SandsPresetCategory::Percussion
            | SandsPresetCategory::Atmospheres
            | SandsPresetCategory::Soundscapes
    ) && low_harm > 0.78
        && hi_harm < 0.14
    {
        hi_ok = false;
    }

    let mut regs = Vec::new();
    if low_ok {
        regs.push(RegisterRange::Low);
    }
    if hi_ok {
        regs.push(RegisterRange::Hi);
    }
    if regs.is_empty() {
        if low_rms >= hi_rms {
            regs.push(RegisterRange::Low);
        } else {
            regs.push(RegisterRange::Hi);
        }
    }
    regs
}

/// Computes the deterministic Tier-2 perceptual acoustic fingerprint (`"afp1:<16-hex-simhash>:<32-hex-erb16>:<8-hex-env>"`)
/// directly from an active `ProbeSession` (before running `CMA-ES`).
pub fn compute_acoustic_fingerprint(session: &ProbeSession) -> String {
    let analyzer = PerceptualAnalyzer::new(session.sample_rate);
    let mut pooled_erb = [0.0f32; NUM_ERB_BANDS];
    let mut w_sum = 0.0f32;

    // Pool mean linear ERB spectrum across C2, C4, C5 probes (indices 0, 1, 2)
    for p in session.training_probes.iter().take(3) {
        let prep = analyzer.prepare_target(&p.audio);
        for (b, slot) in pooled_erb.iter_mut().enumerate() {
            *slot += prep.mean_erb_at(b) * p.weight;
        }
        w_sum += p.weight;
    }
    if w_sum > 1e-6 {
        for v in &mut pooled_erb {
            *v /= w_sum;
        }
    }

    // Compress 48 ERB bands -> 16 mean-centered log-dB macro-bands (invariant to small master volume offsets)
    let mut erb16_db = [0.0f32; 16];
    for g in 0..16 {
        let e = (pooled_erb[g * 3] + pooled_erb[g * 3 + 1] + pooled_erb[g * 3 + 2]) / 3.0;
        erb16_db[g] = 20.0 * (e + 1e-4).log10();
    }
    let mean_db = erb16_db.iter().sum::<f32>() / 16.0;
    let mut erb16_q = [0u8; 16];
    for g in 0..16 {
        // Map relative `[-32 dB, +32 dB]` around mean_db -> `[0..=255]` (`0.25 dB` per step!)
        let rel = (erb16_db[g] - mean_db).clamp(-32.0, 31.75);
        erb16_q[g] = ((rel + 32.0) * 4.0).round().clamp(0.0, 255.0) as u8;
    }

    // Quantize articulation & ADSR envelope signature into 4 bytes (`[mode_glide, atk, dec, sus]`)
    let f = &session.forensics;
    let mode_bit: u8 = match f.detected_voice_mode {
        VoiceMode::Polyphonic => 0,
        VoiceMode::MonoRetrigger => 64,
        VoiceMode::MonoLegatoAcid => 128,
    };
    let glide_q = ((f.estimated_glide_ms / 4.0).round().clamp(0.0, 63.0)) as u8;
    let atk_q = ((f.amp_adsr.attack_ms.max(0.5).ln() / 800.0f32.ln()) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8;
    let dec_q = ((f.amp_adsr.decay_ms.max(10.0).ln() / 3000.0f32.ln()) * 255.0)
        .round()
        .clamp(0.0, 255.0) as u8;
    let sus_q = (f.amp_adsr.sustain.clamp(0.0, 1.0) * 255.0).round() as u8;
    let env4 = [mode_bit | glide_q, atk_q, dec_q, sus_q];

    // 64-bit locality-sensitive SimHash over the 16 relative ERB bands + envelope descriptors
    let mut bit_acc = [0.0f32; 64];
    for (idx, &val) in erb16_q.iter().chain(env4.iter()).enumerate() {
        let centered = (val as f32) - 128.0;
        // Deterministic orthogonal pseudo-random projection per feature
        let seed_bytes = [
            (idx as u8).wrapping_mul(37),
            0xA5,
            (idx as u8).wrapping_add(19),
            0x5A,
        ];
        let proj = Sha256::digest(&seed_bytes);
        for bit in 0..64 {
            let byte = proj[bit / 4];
            let shift = (bit % 4) * 2;
            let sign = if ((byte >> shift) & 1) == 1 { 1.0 } else { -1.0 };
            bit_acc[bit] += centered * sign;
        }
    }
    let mut simhash: u64 = 0;
    for (bit, &v) in bit_acc.iter().enumerate() {
        if v >= 0.0 {
            simhash |= 1u64 << bit;
        }
    }

    format!(
        "afp1:{}:{}:{}",
        hex_encode(&simhash.to_be_bytes()),
        hex_encode(&erb16_q),
        hex_encode(&env4)
    )
}

/// Checks whether two `"afp1:..."` perceptual fingerprints represent the exact same underlying synth patch
/// (e.g. re-saved in `.vstpreset` vs `.fxp`), returning `Some(mean_erb_diff_db)` when they match within tolerance.
pub fn acoustic_fingerprints_match(fp_a: &str, fp_b: &str) -> Option<f32> {
    let parse = |s: &str| -> Option<(u64, [u8; 16], [u8; 4])> {
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() != 4 || parts[0] != "afp1" {
            return None;
        }
        let sh = u64::from_str_radix(parts[1], 16).ok()?;
        if parts[2].len() != 32 || parts[3].len() != 8 {
            return None;
        }
        let mut erb = [0u8; 16];
        for (i, slot) in erb.iter_mut().enumerate() {
            *slot = u8::from_str_radix(&parts[2][i * 2..i * 2 + 2], 16).ok()?;
        }
        let mut env = [0u8; 4];
        for (i, slot) in env.iter_mut().enumerate() {
            *slot = u8::from_str_radix(&parts[3][i * 2..i * 2 + 2], 16).ok()?;
        }
        Some((sh, erb, env))
    };

    let (sh_a, erb_a, env_a) = parse(fp_a)?;
    let (sh_b, erb_b, env_b) = parse(fp_b)?;

    // Voice mode high bits (`env[0] & 0xC0`) must match
    if (env_a[0] & 0xC0) != (env_b[0] & 0xC0) {
        return None;
    }

    let hamming = (sh_a ^ sh_b).count_ones();
    if hamming > 6 {
        return None;
    }

    // 16-band mean absolute dB difference (`0.25 dB` per quant step)
    let erb_l1_db: f32 = erb_a
        .iter()
        .zip(erb_b.iter())
        .map(|(&a, &b)| (a as f32 - b as f32).abs() * 0.25)
        .sum::<f32>()
        / 16.0;

    // ADSR normalized L1 difference
    let env_l1: f32 = env_a[1..]
        .iter()
        .zip(env_b[1..].iter())
        .map(|(&a, &b)| (a as f32 - b as f32).abs() / 255.0)
        .sum::<f32>()
        / 3.0;

    if erb_l1_db <= 0.45 && env_l1 <= 0.08 {
        Some(erb_l1_db)
    } else {
        None
    }
}

/// Attaches full S&S category mapping, `-Low`/`-Hi` register tags, canonical role, and obfuscated SHA-256 signatures to a compiled `PatchSpec`.
pub fn attach_sands_provenance(
    patch: &mut PatchSpec,
    synth_name: &str,
    raw_category: &str,
    folder_hint: &str,
    raw_original_name: &str,
    raw_preset_bytes: &[u8],
    session: &ProbeSession,
) -> PatchProvenance {
    let sands_category =
        classify_sands_category(raw_category, folder_hint, raw_original_name, &session.forensics);
    let registers = detect_register_eligibility(sands_category, &session.forensics);
    let desktop_categories = sands_category.desktop_categories(&registers);
    let role = sands_category.instrument_role().to_string();
    let source_synth_id = canonicalize_synth_id(synth_name);
    let source_synth_hash = compute_synth_id_hash(&source_synth_id);
    let signature_sha256 =
        compute_patch_signature_sha256(&source_synth_hash, sands_category.as_str(), raw_original_name);
    let source_sha256 = compute_source_preset_sha256(&source_synth_id, raw_preset_bytes);
    let acoustic_fingerprint = compute_acoustic_fingerprint(session);

    // Store official S&S base category & sanitized display title directly on `patch`
    patch.category = sands_category.as_str().to_string();
    patch.name = sanitize_public_patch_name(&patch.name);

    let prov = PatchProvenance {
        sands_category,
        role,
        registers,
        desktop_categories,
        source_synth_hash,
        signature_sha256,
        source_sha256,
        acoustic_fingerprint,
    };
    patch.provenance = Some(prov.clone());
    prov
}

// ============================================================================
// Incremental Two-Tier Deduplication Ledger & Dual S&S Manifest Schema
// ============================================================================

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct QaGateConfig {
    /// Maximum allowed held-out Log-ERB perceptual envelope error in dB.
    pub max_erb_db: f32,
    /// Minimum required held-out timbre cosine similarity (`0.0..=1.0`).
    pub min_cosine_sim: f32,
    /// Minimum audible RMS floor on the held-out sequence.
    pub min_rms: f32,
    /// Maximum allowed sample peak before rejection.
    pub max_peak: f32,
}

impl Default for QaGateConfig {
    fn default() -> Self {
        Self {
            max_erb_db: 8.5,
            min_cosine_sim: 0.90,
            min_rms: 5e-4,
            max_peak: 1.05,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QaGateVerdict {
    pub passed: bool,
    pub held_out_sequence_id: String,
    pub erb_envelope_db: f32,
    pub multi_res_stft_db: f32,
    pub timbre_cosine_sim: f32,
    pub envelope_correlation: f32,
    pub peak: f32,
    pub rms: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_reason: Option<String>,
}

pub fn evaluate_qa_gate(
    cfg: QaGateConfig,
    sequence_id: &str,
    metrics: &PerceptualMetrics,
    rms: f32,
    peak: f32,
    all_finite: bool,
) -> QaGateVerdict {
    let mut reasons = Vec::new();
    if !all_finite {
        reasons.push("non-finite NaN/Inf samples".to_string());
    }
    if rms < cfg.min_rms {
        reasons.push(format!("silent/low RMS ({rms:.5} < {:.5})", cfg.min_rms));
    }
    if peak > cfg.max_peak {
        reasons.push(format!("clipping peak ({peak:.3} > {:.3})", cfg.max_peak));
    }
    if metrics.erb_envelope_db > cfg.max_erb_db {
        reasons.push(format!(
            "ERB error {:.2} dB > {:.2} dB gate",
            metrics.erb_envelope_db, cfg.max_erb_db
        ));
    }
    if metrics.timbre_cosine_sim < cfg.min_cosine_sim {
        reasons.push(format!(
            "timbre cosine {:.3} < {:.3} gate",
            metrics.timbre_cosine_sim, cfg.min_cosine_sim
        ));
    }

    QaGateVerdict {
        passed: reasons.is_empty(),
        held_out_sequence_id: sequence_id.to_string(),
        erb_envelope_db: metrics.erb_envelope_db,
        multi_res_stft_db: metrics.multi_res_stft_db,
        timbre_cosine_sim: metrics.timbre_cosine_sim,
        envelope_correlation: metrics.envelope_correlation,
        peak,
        rms,
        failure_reason: if reasons.is_empty() {
            None
        } else {
            Some(reasons.join("; "))
        },
    }
}

/// Entry in Web Lab Schema-v1 `preset-manifest.json` (source synthesizer names obfuscated via SHA-256 hashes).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebManifestPresetEntry {
    pub id: String,
    pub name: String,
    pub category: String,
    pub role: String,
    pub registers: Vec<RegisterRange>,
    pub desktop_categories: Vec<String>,
    pub patch_path: String,
    pub size_bytes: usize,
    pub sha256: String,
    pub source_synth_hash: String,
    pub signature_sha256: String,
    pub source_sha256: String,
    pub acoustic_fingerprint: String,
    /// 12-byte quantized synthesis motion/saturation/FX vector (`"s12:<24-hex>"`) for perceptual + physical similarity search.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub style_vector: Option<String>,
    pub shuffle_eligible: bool,
    pub qa_metrics: QaGateVerdict,
}

/// Computes the 12-byte (`"s12:<24-hex>"`) synthesis motion, spectral-tilt, grit, and stereo FX vector
/// directly from a compiled `PatchSpec` + its `afp1` fingerprint for sub-millisecond similarity search.
pub fn compute_style_vector_hex(patch: &PatchSpec, acoustic_fp: &str) -> String {
    use simulacrum_core::VoiceGeneratorSpec;

    let mut erb_db = [0.0f32; 16];
    let parts: Vec<&str> = acoustic_fp.split(':').collect();
    if parts.len() == 4 && parts[0] == "afp1" && parts[2].len() == 32 {
        for (i, slot) in erb_db.iter_mut().enumerate() {
            if let Ok(b) = u8::from_str_radix(&parts[2][i * 2..i * 2 + 2], 16) {
                *slot = (b as f32) * 0.25;
            }
        }
    }

    let low_e: f32 = erb_db[0..5].iter().sum::<f32>() / 5.0;
    let bite_e: f32 = erb_db[6..12].iter().sum::<f32>() / 6.0;
    let air_e: f32 = erb_db[12..16].iter().sum::<f32>() / 4.0;
    let tilt_bite = ((bite_e - low_e + 32.0) / 64.0).clamp(0.0, 1.0);
    let tilt_air = ((air_e - low_e + 32.0) / 64.0).clamp(0.0, 1.0);

    let cut_norm = ((patch.filter.cutoff_hz.max(40.0) / 40.0).ln() / (18_000.0f32 / 40.0).ln())
        .clamp(0.0, 1.0);
    let res_norm = patch.filter.resonance.clamp(0.0, 1.0);
    let fenv_norm = ((patch.filter.env_mod_octaves.clamp(-4.0, 4.0) + 4.0) / 8.0).clamp(0.0, 1.0);
    let lfo_vib = (patch.lfo.pitch_vibrato_cents.abs() / 50.0).clamp(0.0, 1.0);
    let lfo_mod =
        (patch.lfo.amp_tremolo.abs() * 2.0 + patch.filter.lfo_mod_octaves.abs() * 0.5).clamp(0.0, 1.0);

    let curve_nonlin = (patch.waveshaper.curve[12] - 0.5).abs();
    let ws_term = (patch.waveshaper.mix
        * (1.0 + patch.waveshaper.pre_gain.max(0.0)).ln()
        * (0.5 + curve_nonlin))
        / 2.2;
    let fx_drive_term = (patch.fx.drive_mix * patch.fx.drive_amount) / 5.0;
    let grit = (ws_term + fx_drive_term).clamp(0.0, 1.0);

    let (detune_cents, stereo_spread) = match &patch.generator {
        VoiceGeneratorSpec::Wavetable(wt) => (wt.unison_detune_cents, wt.stereo_spread),
        VoiceGeneratorSpec::VirtualAnalog(va) => (va.unison_detune_cents, va.stereo_spread),
        VoiceGeneratorSpec::FmOperators(_) => (0.0, 0.15),
        VoiceGeneratorSpec::HybridWtVa { wavetable, va, va_mix } => {
            let m = va_mix.clamp(0.0, 1.0);
            (
                wavetable.unison_detune_cents * (1.0 - m) + va.unison_detune_cents * m,
                wavetable.stereo_spread * (1.0 - m) + va.stereo_spread * m,
            )
        }
    };
    let detune = (detune_cents / 40.0).clamp(0.0, 1.0);
    let width = stereo_spread.clamp(0.0, 1.0);
    let noise =
        (patch.transient.sustain_noise_level * 2.5 + patch.transient.attack_burst_level).clamp(0.0, 1.0);
    let reverb_chorus = (0.5 * patch.fx.reverb_mix + 0.5 * patch.fx.chorus_mix).clamp(0.0, 1.0);

    let vals = [
        tilt_bite,
        tilt_air,
        cut_norm,
        res_norm,
        fenv_norm,
        lfo_vib,
        lfo_mod,
        grit,
        detune,
        width,
        noise,
        reverb_chorus,
    ];
    let mut bytes = [0u8; 12];
    for (i, &v) in vals.iter().enumerate() {
        bytes[i] = (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    }
    format!("s12:{}", hex_encode(&bytes))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebPresetManifestStats {
    pub total_presets: usize,
    pub shuffle_eligible: usize,
    pub roles: BTreeMap<String, usize>,
    pub categories: BTreeMap<String, usize>,
    pub desktop_buckets: BTreeMap<String, usize>,
}

/// Web Lab Schema-v1 `preset-manifest.json` written by `simulacrum crawl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct WebPresetManifest {
    pub schema_version: u32,
    pub engine: String,
    pub stats: WebPresetManifestStats,
    pub presets: Vec<WebManifestPresetEntry>,
}

/// Desktop `EnginePresetService` 44-bucket compatible manifest (`desktop-category-manifest.json`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DesktopCategoryManifest {
    pub plugin: String,
    pub version: String,
    pub presets: Vec<DesktopPresetRef>,
    pub buckets: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DesktopPresetRef {
    pub name: String,
    pub category: String,
    pub patch_path: String,
    pub source_synth_hash: String,
    pub signature_sha256: String,
    pub source_sha256: String,
}

/// Stateful library ledger supporting incremental idempotent re-imports across multiple preset packs & synths.
pub struct FoundryCatalogLedger {
    pub entries: Vec<WebManifestPresetEntry>,
    by_source_sha: HashMap<String, String>,
    by_signature_sha: HashMap<String, String>,
    used_ids: HashSet<String>,
    used_names_per_category: HashSet<(String, String)>,
}

impl Default for FoundryCatalogLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl FoundryCatalogLedger {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            by_source_sha: HashMap::new(),
            by_signature_sha: HashMap::new(),
            used_ids: HashSet::new(),
            used_names_per_category: HashSet::new(),
        }
    }

    /// Loads an existing `<library_dir>/preset-manifest.json` if present so subsequent imports skip duplicates cleanly.
    pub fn load_or_create(library_dir: &Path) -> Result<Self, String> {
        let manifest_path = library_dir.join("preset-manifest.json");
        if !manifest_path.exists() {
            return Ok(Self::new());
        }
        let txt = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("Failed reading {}: {e}", manifest_path.display()))?;
        let manifest: WebPresetManifest = serde_json::from_str(&txt)
            .map_err(|e| format!("Invalid preset-manifest.json in {}: {e}", manifest_path.display()))?;

        let mut ledger = Self::new();
        for e in manifest.presets {
            ledger.index_entry(e);
        }
        Ok(ledger)
    }

    fn index_entry(&mut self, entry: WebManifestPresetEntry) {
        self.by_source_sha
            .insert(entry.source_sha256.clone(), entry.id.clone());
        if !entry.signature_sha256.is_empty() {
            self.by_signature_sha
                .entry(entry.signature_sha256.clone())
                .or_insert_with(|| entry.id.clone());
        }
        self.used_ids.insert(entry.id.clone());
        self.used_names_per_category.insert((
            entry.category.to_ascii_lowercase(),
            entry.name.to_ascii_lowercase(),
        ));
        self.entries.push(entry);
    }

    /// Tier-1a pre-probe fast check (`O(1)`, `< 1 ms`): returns the existing preset ID if `source_sha256` was already imported.
    pub fn find_exact_source_duplicate(&self, source_sha256: &str) -> Option<&str> {
        self.by_source_sha.get(source_sha256).map(|s| s.as_str())
    }

    /// Tier-1b signature check (`O(1)`): returns the existing preset ID matching `SHA-256(synth_hash + category + patch_name)`.
    pub fn find_signature_duplicate(&self, signature_sha256: &str) -> Option<&str> {
        self.by_signature_sha
            .get(signature_sha256)
            .map(|s| s.as_str())
    }

    /// Tier-2 post-probe check (before `CMA-ES` compile!): returns `(existing_id, erb_diff_db)` if an acoustically
    /// identical patch from the same source synth (`source_synth_hash`) is already in the catalog.
    pub fn find_acoustic_duplicate(
        &self,
        source_synth_id_or_hash: &str,
        candidate_afp: &str,
    ) -> Option<(&str, f32)> {
        let target_hash = compute_synth_id_hash(source_synth_id_or_hash);
        for e in &self.entries {
            if e.source_synth_hash == target_hash {
                if let Some(diff_db) =
                    acoustic_fingerprints_match(&e.acoustic_fingerprint, candidate_afp)
                {
                    return Some((e.id.as_str(), diff_db));
                }
            }
        }
        None
    }

    /// Sanitizes display name, disambiguates same-name distinct patches within `sands_category`, and assigns an
    /// obfuscated deterministic hash ID (`"sim_<16-hex>"`).
    pub fn allocate_unique_name_and_id(
        &self,
        source_sha256: &str,
        sands_category: SandsPresetCategory,
        raw_name: &str,
        source_pack: Option<&str>,
    ) -> (String, String) {
        let cat_lower = sands_category.as_str().to_ascii_lowercase();
        let clean_name = sanitize_public_patch_name(raw_name);

        let mut chosen_name = clean_name.clone();
        if self
            .used_names_per_category
            .contains(&(cat_lower.clone(), chosen_name.to_ascii_lowercase()))
        {
            if let Some(pack) = source_pack
                .map(sanitize_public_patch_name)
                .filter(|p| !p.is_empty() && p != "Untitled Patch")
            {
                let with_pack = format!("{clean_name} ({pack})");
                if !self
                    .used_names_per_category
                    .contains(&(cat_lower.clone(), with_pack.to_ascii_lowercase()))
                {
                    chosen_name = with_pack;
                }
            }
            let mut n = 2usize;
            while self
                .used_names_per_category
                .contains(&(cat_lower.clone(), chosen_name.to_ascii_lowercase()))
            {
                chosen_name = format!("{clean_name} ({n})");
                n += 1;
            }
        }

        let hash_base = compute_obfuscated_preset_id(source_sha256);
        let mut chosen_id = hash_base.clone();
        let mut k = 2usize;
        while self.used_ids.contains(&chosen_id) {
            chosen_id = format!("{hash_base}_{k}");
            k += 1;
        }

        (chosen_name, chosen_id)
    }

    /// Commits a newly compiled, QA-verified `PatchSpec` to `<library_dir>/patches/` and updates the in-memory ledger.
    pub fn insert_compiled_patch(
        &mut self,
        library_dir: &Path,
        preset_id: String,
        mut patch: PatchSpec,
        qa_verdict: QaGateVerdict,
    ) -> Result<PathBuf, String> {
        let prov = patch
            .provenance
            .clone()
            .ok_or_else(|| "PatchSpec missing PatchProvenance before catalog insertion".to_string())?;

        let file_stem = preset_id.replace('/', "__");
        let rel_patch_path = format!("patches/{file_stem}.json");
        let full_patch_path = library_dir.join(&rel_patch_path);
        if let Some(parent) = full_patch_path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }

        // Ensure `patch.category` matches official 24-category string & name is sanitized
        patch.category = prov.sands_category.as_str().to_string();
        patch.name = sanitize_public_patch_name(&patch.name);
        let json_bytes = serde_json::to_vec_pretty(&patch).map_err(|e| e.to_string())?;
        let compiled_sha256 = hex_encode(&Sha256::digest(&json_bytes));
        std::fs::write(&full_patch_path, &json_bytes).map_err(|e| e.to_string())?;

        let style_vector = Some(compute_style_vector_hex(&patch, &prov.acoustic_fingerprint));
        let entry = WebManifestPresetEntry {
            id: preset_id,
            name: patch.name.clone(),
            category: prov.sands_category.as_str().to_string(),
            role: prov.role.clone(),
            registers: prov.registers.clone(),
            desktop_categories: prov.desktop_categories.clone(),
            patch_path: rel_patch_path,
            size_bytes: json_bytes.len(),
            sha256: compiled_sha256,
            source_synth_hash: prov.source_synth_hash,
            signature_sha256: prov.signature_sha256,
            source_sha256: prov.source_sha256,
            acoustic_fingerprint: prov.acoustic_fingerprint,
            style_vector,
            shuffle_eligible: qa_verdict.passed,
            qa_metrics: qa_verdict,
        };
        self.index_entry(entry);
        Ok(full_patch_path)
    }

    /// Writes both Web Lab `preset-manifest.json` and Desktop 44-bucket `desktop-category-manifest.json`.
    pub fn write_manifests(&self, library_dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(library_dir).map_err(|e| e.to_string())?;

        let mut roles = BTreeMap::new();
        let mut categories = BTreeMap::new();
        let mut desktop_buckets = BTreeMap::new();
        let mut shuffle_eligible = 0usize;

        let mut desktop_refs = Vec::new();
        let mut bucket_map: BTreeMap<String, Vec<String>> = BTreeMap::new();

        for e in &self.entries {
            if e.shuffle_eligible {
                shuffle_eligible += 1;
            }
            *roles.entry(e.role.clone()).or_insert(0) += 1;
            *categories.entry(e.category.clone()).or_insert(0) += 1;
            for dc in &e.desktop_categories {
                *desktop_buckets.entry(dc.clone()).or_insert(0) += 1;
                desktop_refs.push(DesktopPresetRef {
                    name: e.name.clone(),
                    category: dc.clone(),
                    patch_path: e.patch_path.clone(),
                    source_synth_hash: e.source_synth_hash.clone(),
                    signature_sha256: e.signature_sha256.clone(),
                    source_sha256: e.source_sha256.clone(),
                });
                bucket_map
                    .entry(dc.clone())
                    .or_default()
                    .push(e.patch_path.clone());
            }
        }

        let web_manifest = WebPresetManifest {
            schema_version: 1,
            engine: "simulacrum-wasm-headless".to_string(),
            stats: WebPresetManifestStats {
                total_presets: self.entries.len(),
                shuffle_eligible,
                roles,
                categories,
                desktop_buckets,
            },
            presets: self.entries.clone(),
        };
        let web_json = serde_json::to_string_pretty(&web_manifest).map_err(|e| e.to_string())?;
        std::fs::write(library_dir.join("preset-manifest.json"), web_json)
            .map_err(|e| e.to_string())?;

        let desktop_manifest = DesktopCategoryManifest {
            plugin: "Simulacrum".to_string(),
            version: "1.0".to_string(),
            presets: desktop_refs,
            buckets: bucket_map,
        };
        let desktop_json =
            serde_json::to_string_pretty(&desktop_manifest).map_err(|e| e.to_string())?;
        std::fs::write(
            library_dir.join("desktop-category-manifest.json"),
            desktop_json,
        )
        .map_err(|e| e.to_string())?;

        Ok(())
    }
}

pub fn slugify(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_dash = false;
    for c in s.chars() {
        if c.is_ascii_alphanumeric() {
            out.push(c.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let clean = out.trim_matches('-').to_string();
    if clean.is_empty() {
        "patch".to_string()
    } else {
        clean
    }
}

/// Selects the appropriate held-out musical validation sequence for a patch category/articulation.
pub fn pick_validation_sequence(
    sands_category: SandsPresetCategory,
    forensics: &ProbeForensics,
    sr: f32,
) -> MusicalSequence {
    if forensics.detected_voice_mode == VoiceMode::MonoLegatoAcid {
        acid_bassline_sequence(sr)
    } else if matches!(
        sands_category,
        SandsPresetCategory::Pads
            | SandsPresetCategory::Brass
            | SandsPresetCategory::Strings
            | SandsPresetCategory::Atmospheres
            | SandsPresetCategory::Drones
            | SandsPresetCategory::Soundscapes
            | SandsPresetCategory::Organs
            | SandsPresetCategory::Vocals
    ) {
        poly_chord_progression(sr)
    } else {
        expressive_keys_phrase(sr)
    }
}

/// Metadata extracted directly from a discovered preset file on disk before probing.
#[derive(Debug, Clone)]
pub struct DiscoveredPresetMeta {
    pub path: PathBuf,
    pub display_name: String,
    pub embedded_category: String,
    pub folder_hint: String,
    pub pack_label: Option<String>,
}

/// Recursively discovers preset files inside `bank_dir` matching `allowed_exts`
/// (excluding manifest/report metadata JSON files).
pub fn discover_preset_files(
    bank_dir: &Path,
    allowed_exts: &[String],
) -> Result<Vec<DiscoveredPresetMeta>, String> {
    if !bank_dir.exists() {
        return Err(format!("Preset bank directory does not exist: {}", bank_dir.display()));
    }
    let mut paths = Vec::new();
    collect_files_recursive(bank_dir, allowed_exts, &mut paths)?;
    paths.sort();

    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        let rel = p.strip_prefix(bank_dir).unwrap_or(&p);
        // Skip template, tutorial, and duplicate MIDI Program cache subfolders
        let skip_folder = rel.parent().is_some_and(|par| {
            par.components().any(|comp| {
                let seg = comp
                    .as_os_str()
                    .to_string_lossy()
                    .trim()
                    .to_ascii_lowercase();
                let stripped = seg
                    .trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ' ');
                matches!(
                    stripped,
                    "template" | "templates" | "tutorial" | "tutorials" | "midi programs"
                )
            })
        });
        if skip_folder {
            continue;
        }

        let folder_hint = rel
            .parent()
            .map(|par| par.to_string_lossy().into_owned())
            .unwrap_or_default();
        let mut pack_label = rel
            .parent()
            .and_then(|par| par.file_name())
            .map(|os| os.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty());

        let stem = p
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "Patch".to_string());
        let stem_lower = stem.trim().to_ascii_lowercase();
        if stem_lower.starts_with("init ")
            || stem_lower == "init"
            || stem_lower.starts_with("template ")
        {
            continue;
        }
        // If curated Surge XT export ends in `-sas-low` or `-sas-hi`, prefer `"Low"` / `"Hi"` as collision disambiguator
        if stem_lower.ends_with("-sas-low") || stem_lower.ends_with("_sas_low") {
            pack_label = Some("Low".to_string());
        } else if stem_lower.ends_with("-sas-hi") || stem_lower.ends_with("_sas_hi") {
            pack_label = Some("Hi".to_string());
        }

        let (display_name, embedded_category) = extract_embedded_preset_hints(&p, &stem);
        let cat_lower = embedded_category.trim().to_ascii_lowercase();
        if cat_lower == "template" || cat_lower == "other:templates" {
            continue;
        }

        out.push(DiscoveredPresetMeta {
            path: p,
            display_name,
            embedded_category,
            folder_hint,
            pack_label,
        });
    }
    Ok(out)
}

fn collect_files_recursive(
    dir: &Path,
    allowed_exts: &[String],
    out: &mut Vec<PathBuf>,
) -> Result<(), String> {
    if dir.is_file() {
        out.push(dir.to_path_buf());
        return Ok(());
    }
    let rd = std::fs::read_dir(dir)
        .map_err(|e| format!("Failed reading directory {}: {e}", dir.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.is_dir() {
            collect_files_recursive(&path, allowed_exts, out)?;
            continue;
        }
        let Some(ext) = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()) else {
            continue;
        };
        if !allowed_exts.iter().any(|a| a == &ext) {
            continue;
        }
        if ext == "json" {
            let fname = path
                .file_name()
                .map(|n| n.to_string_lossy().to_ascii_lowercase())
                .unwrap_or_default();
            if fname.contains("manifest")
                || fname.contains("report")
                || fname == "package.json"
                || fname == "tsconfig.json"
            {
                continue;
            }
        }
        out.push(path);
    }
    Ok(())
}

/// Extracts optional embedded name/category hints from JSON, `.vital`, `.nksf`, `.fxp`, `.h2p`, or filename stems.
fn extract_embedded_preset_hints(path: &Path, fallback_stem: &str) -> (String, String) {
    let clean_stem = prettify_stem(fallback_stem);
    let Ok(bytes) = std::fs::read(path) else {
        return (clean_stem, String::new());
    };
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    if ext == "json" || ext == "vital" {
        if let Ok(val) = serde_json::from_slice::<serde_json::Value>(&bytes) {
            let name = val
                .get("preset_name")
                .or_else(|| val.get("name"))
                .and_then(|v| v.as_str())
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| clean_stem.clone());
            let cat = val
                .get("preset_style")
                .or_else(|| val.get("category"))
                .or_else(|| val.get("role"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string();
            return (name, cat);
        }
    }

    // Native Instruments `.nksf` RIFF `NISI` chunk contains readable category keywords
    if ext == "nksf" && bytes.len() > 32 && &bytes[0..4] == b"RIFF" {
        let head_ascii = String::from_utf8_lossy(&bytes[..bytes.len().min(2048)]).to_ascii_lowercase();
        let ni_cat = [
            ("808", "808s"),
            ("synth bass", "Basses"),
            ("bass", "Basses"),
            ("brass", "Brass"),
            ("bowed strings", "Strings"),
            ("plucked strings", "Plucks"),
            ("mallet", "Mallets"),
            ("organ", "Organs"),
            ("piano", "Keys"),
            ("synth pad", "Pads"),
            ("pad", "Pads"),
            ("vocal", "Vocals"),
            ("flute", "Winds"),
            ("reed", "Winds"),
            ("sound effects", "FX"),
            ("drums", "Percussion"),
            ("percussion", "Percussion"),
            ("synth lead", "Synths"),
            ("lead", "Synths"),
        ]
        .iter()
        .find(|(needle, _)| head_ascii.contains(needle))
        .map(|(_, c)| (*c).to_string())
        .unwrap_or_default();
        return (clean_stem, ni_cat);
    }

    // Check `.fxp` chunk for embedded XML `category="..."` (used by Surge XT / u-he / OB-Xf XML chunks)
    if ext == "fxp" && bytes.len() > 64 {
        let ascii = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]);
        let embedded_cat = extract_xml_attr(&ascii, "category=\"").unwrap_or_default();
        return (clean_stem, embedded_cat);
    }

    // u-he Diva / Repro / Hive `.h2p` `/*@Meta ... Categories:\n'Bass:Analogue' */` header
    if ext == "h2p" && !bytes.is_empty() {
        let ascii = String::from_utf8_lossy(&bytes[..bytes.len().min(2048)]);
        if let Some(pos) = ascii.find("Categories:") {
            let after = &ascii[pos + "Categories:".len()..];
            if let Some(q1) = after.find('\'') {
                let rest = &after[q1 + 1..];
                if let Some(q2) = rest.find('\'') {
                    return (clean_stem, rest[..q2].trim().to_string());
                }
            }
        }
    }

    (clean_stem, String::new())
}

fn extract_xml_attr(haystack: &str, needle: &str) -> Option<String> {
    let start = haystack.find(needle)? + needle.len();
    let rest = &haystack[start..];
    let end = rest.find('"')?;
    let val = rest[..end].trim();
    if val.is_empty() {
        None
    } else {
        Some(val.to_string())
    }
}

fn prettify_stem(stem: &str) -> String {
    let mut s = stem.trim().to_string();
    // Strip internal `-sas-low` / `-sas-hi` export suffixes from curated Surge XT filenames
    for suf in [
        "-sas-low", "-sas-hi", "_sas_low", "_sas_hi", "-sas", "_sas",
    ] {
        if s.to_ascii_lowercase().ends_with(suf) {
            let cut = s.len() - suf.len();
            s.truncate(cut);
            break;
        }
    }
    // Strip trailing artist bracket tags like `[ASL]` only if desired? Keep artist tag or trim whitespace cleanly:
    let replaced = s.replace('_', " ");
    let trimmed = replaced.trim();
    if trimmed.is_empty() {
        "Untitled Patch".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Outcome record for a single preset visited by `crawl_preset_bank`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum CrawlItemOutcome {
    SkippedExactSourceSha {
        source_path: String,
        matched_preset_id: String,
        source_sha256: String,
    },
    SkippedAcousticDuplicate {
        source_path: String,
        matched_preset_id: String,
        erb_diff_db: f32,
        acoustic_fingerprint: String,
    },
    Accepted {
        source_path: String,
        preset_id: String,
        display_name: String,
        sands_category: String,
        role: String,
        desktop_categories: Vec<String>,
        retried: bool,
        compile_seconds: f32,
        qa: QaGateVerdict,
    },
    RejectedQaGate {
        source_path: String,
        display_name: String,
        sands_category: String,
        qa: QaGateVerdict,
    },
    FailedProbeOrLoad {
        source_path: String,
        error: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrawlBatchReport {
    pub synth_name: String,
    pub synth_id: String,
    pub discovered_files: usize,
    pub skipped_exact_source_sha: usize,
    pub skipped_acoustic_duplicate: usize,
    pub compiled_accepted: usize,
    pub retried_and_accepted: usize,
    pub rejected_qa_gate: usize,
    pub failed_load_or_probe: usize,
    pub disambiguated_same_name: usize,
    pub total_catalog_presets: usize,
    pub items: Vec<CrawlItemOutcome>,
}

pub struct CrawlOptions {
    pub synth_name: String,
    pub sample_rate: f32,
    pub generations: usize,
    pub limit: Option<usize>,
    pub shard_index: usize,
    pub shard_count: usize,
    pub force_recompile: bool,
    pub keep_rejected: bool,
    pub qa_gate: QaGateConfig,
    /// Optional directory to save up to `showcase_max` paired `[Original -> 0.5s pause -> Simulacrum]` A/B WAV files.
    pub showcase_ab_dir: Option<PathBuf>,
    pub showcase_max: usize,
}

/// Unattended batch patch crawler:
/// - Performs Tier-1 `source_sha256` pre-probe instant skip and Tier-2 `afp1` post-probe acoustic dedup
/// - Maps every preset to the 24 official S&S categories + 44 Desktop `-Low`/`-Hi` buckets + Web `role`
/// - Disambiguates same-name distinct sounds
/// - Runs held-out musical sequence QA gate (with 1 automatic 2x-generation retry on borderline patches)
/// - Incrementally flushes `preset-manifest.json`, `desktop-category-manifest.json`, and `crawl-report.json`
pub fn crawl_preset_bank<F>(
    bank_dir: &Path,
    out_library: &Path,
    allowed_exts: &[String],
    opts: &CrawlOptions,
    mut make_oracle: F,
) -> Result<CrawlBatchReport, String>
where
    F: FnMut(&DiscoveredPresetMeta, &[u8]) -> Result<Box<dyn TargetOracle>, String>,
{
    let mut discovered = discover_preset_files(bank_dir, allowed_exts)?;
    if opts.shard_count > 1 {
        discovered = discovered
            .into_iter()
            .enumerate()
            .filter_map(|(i, item)| {
                if i % opts.shard_count == opts.shard_index {
                    Some(item)
                } else {
                    None
                }
            })
            .collect();
    }
    if let Some(max_n) = opts.limit {
        discovered.truncate(max_n);
    }

    let mut ledger = if opts.force_recompile {
        FoundryCatalogLedger::new()
    } else {
        FoundryCatalogLedger::load_or_create(out_library)?
    };

    let synth_id = canonicalize_synth_id(&opts.synth_name);
    let analyzer = PerceptualAnalyzer::new(opts.sample_rate);

    let mut report = CrawlBatchReport {
        synth_name: opts.synth_name.clone(),
        synth_id: synth_id.clone(),
        discovered_files: discovered.len(),
        skipped_exact_source_sha: 0,
        skipped_acoustic_duplicate: 0,
        compiled_accepted: 0,
        retried_and_accepted: 0,
        rejected_qa_gate: 0,
        failed_load_or_probe: 0,
        disambiguated_same_name: 0,
        total_catalog_presets: ledger.entries.len(),
        items: Vec::with_capacity(discovered.len()),
    };

    for (idx, item) in discovered.iter().enumerate() {
        let rel_display = item
            .path
            .strip_prefix(bank_dir)
            .unwrap_or(&item.path)
            .to_string_lossy()
            .into_owned();

        let raw_bytes = match std::fs::read(&item.path) {
            Ok(b) => b,
            Err(e) => {
                report.failed_load_or_probe += 1;
                report.items.push(CrawlItemOutcome::FailedProbeOrLoad {
                    source_path: rel_display,
                    error: format!("Read error: {e}"),
                });
                continue;
            }
        };

        // 1. TIER-1 DEDUP (Pre-Probe, O(1), < 1 ms): SHA-256(synth_id + raw_preset_bytes)
        let source_sha = compute_source_preset_sha256(&synth_id, &raw_bytes);
        if !opts.force_recompile {
            if let Some(existing_id) = ledger.find_exact_source_duplicate(&source_sha) {
                let matched = existing_id.to_string();
                println!(
                    "[{}/{}] SKIP (Tier-1 exact source_sha256 -> {}): {}",
                    idx + 1,
                    discovered.len(),
                    matched,
                    rel_display
                );
                report.skipped_exact_source_sha += 1;
                report.items.push(CrawlItemOutcome::SkippedExactSourceSha {
                    source_path: rel_display,
                    matched_preset_id: matched,
                    source_sha256: source_sha,
                });
                continue;
            }
        }

        // 2. Instantiate target oracle & run active diagnostic MIDI probes
        let oracle = match make_oracle(item, &raw_bytes) {
            Ok(o) => o,
            Err(e) => {
                println!(
                    "[{}/{}] FAIL (Oracle load): {} -> {}",
                    idx + 1,
                    discovered.len(),
                    rel_display,
                    e
                );
                report.failed_load_or_probe += 1;
                report.items.push(CrawlItemOutcome::FailedProbeOrLoad {
                    source_path: rel_display,
                    error: e,
                });
                continue;
            }
        };

        let session = match run_active_probes(oracle.as_ref(), opts.sample_rate) {
            Ok(s) => s,
            Err(e) => {
                println!(
                    "[{}/{}] FAIL (Active probe): {} -> {}",
                    idx + 1,
                    discovered.len(),
                    rel_display,
                    e
                );
                report.failed_load_or_probe += 1;
                report.items.push(CrawlItemOutcome::FailedProbeOrLoad {
                    source_path: rel_display,
                    error: e,
                });
                continue;
            }
        };

        if session.forensics.reference_rms < 5e-5 {
            println!(
                "[{}/{}] FAIL (Silent target preset, RMS={:.6}): {}",
                idx + 1,
                discovered.len(),
                session.forensics.reference_rms,
                rel_display
            );
            report.failed_load_or_probe += 1;
            report.items.push(CrawlItemOutcome::FailedProbeOrLoad {
                source_path: rel_display,
                error: "Target preset rendered silence on C4 probe".to_string(),
            });
            continue;
        }

        // 3. TIER-2 DEDUP (Post-Probe, Pre-CMA-ES): Deterministic perceptual acoustic fingerprint
        let candidate_afp = compute_acoustic_fingerprint(&session);
        if !opts.force_recompile {
            if let Some((existing_id, diff_db)) =
                ledger.find_acoustic_duplicate(&synth_id, &candidate_afp)
            {
                let matched = existing_id.to_string();
                println!(
                    "[{}/{}] SKIP (Tier-2 acoustic duplicate of {}, ΔERB={:.2} dB): {}",
                    idx + 1,
                    discovered.len(),
                    matched,
                    diff_db,
                    rel_display
                );
                report.skipped_acoustic_duplicate += 1;
                report.items.push(CrawlItemOutcome::SkippedAcousticDuplicate {
                    source_path: rel_display,
                    matched_preset_id: matched,
                    erb_diff_db: diff_db,
                    acoustic_fingerprint: candidate_afp,
                });
                continue;
            }
        }

        // 4. Map to official 24 S&S category + disambiguate display name if another distinct patch has the same name
        let sands_cat = classify_sands_category(
            &item.embedded_category,
            &item.folder_hint,
            &item.display_name,
            &session.forensics,
        );
        let (unique_name, preset_id) = ledger.allocate_unique_name_and_id(
            &source_sha,
            sands_cat,
            &item.display_name,
            item.pack_label.as_deref(),
        );
        if unique_name != sanitize_public_patch_name(&item.display_name) {
            report.disambiguated_same_name += 1;
        }

        // 5. Bi-Level Inverse Compilation + Held-Out Musical Sequence Automated QA Gate (with 1 auto-retry)
        let seq = pick_validation_sequence(sands_cat, &session.forensics, opts.sample_rate);
        let target_seq_buf = match oracle.render(opts.sample_rate, seq.total_frames, &seq.events) {
            Ok(b) => b,
            Err(e) => {
                report.failed_load_or_probe += 1;
                report.items.push(CrawlItemOutcome::FailedProbeOrLoad {
                    source_path: rel_display,
                    error: format!("Held-out target render failed: {e}"),
                });
                continue;
            }
        };
        let target_seq_prep = analyzer.prepare_target(&target_seq_buf);

        let base_cfg = CompilerConfig {
            generations: opts.generations,
            population: 16,
            polish_steps: 2,
        };
        let (mut compiled_patch, mut comp_rep) = compile_patch_from_probes(
            &unique_name,
            sands_cat.as_str(),
            &session,
            base_cfg,
        );
        let mut qa = verify_compiled_on_sequence(
            &compiled_patch,
            opts.sample_rate,
            &seq,
            &analyzer,
            &target_seq_prep,
            opts.qa_gate,
        );
        let mut retried = false;

        // Only trigger a focused retry when Try 1 is a genuine borderline near-miss
        // (avoids burning compute on non-tonal SFX/noise/drum-kit/formant-growl presets).
        let is_borderline = qa.rms >= opts.qa_gate.min_rms
            && qa.peak <= opts.qa_gate.max_peak
            && qa.erb_envelope_db <= opts.qa_gate.max_erb_db + 1.0
            && qa.timbre_cosine_sim >= opts.qa_gate.min_cosine_sim - 0.035;

        if !qa.passed && is_borderline {
            retried = true;
            let retry_cfg = CompilerConfig {
                generations: (opts.generations + 6).max(16),
                population: 16,
                polish_steps: 2,
            };
            let (retry_patch, retry_rep) = compile_patch_from_probes(
                &unique_name,
                sands_cat.as_str(),
                &session,
                retry_cfg,
            );
            let retry_qa = verify_compiled_on_sequence(
                &retry_patch,
                opts.sample_rate,
                &seq,
                &analyzer,
                &target_seq_prep,
                opts.qa_gate,
            );
            if retry_qa.passed || retry_qa.erb_envelope_db < qa.erb_envelope_db {
                compiled_patch = retry_patch;
                comp_rep = retry_rep;
                qa = retry_qa;
            }
        }

        let prov = attach_sands_provenance(
            &mut compiled_patch,
            &opts.synth_name,
            &item.embedded_category,
            &item.folder_hint,
            &item.display_name,
            &raw_bytes,
            &session,
        );

        if qa.passed || opts.keep_rejected {
            if qa.passed && report.compiled_accepted < opts.showcase_max {
                if let Some(ref ab_dir) = opts.showcase_ab_dir {
                    let _ = write_ab_showcase_pair(
                        ab_dir,
                        &preset_id,
                        opts.sample_rate,
                        &target_seq_buf,
                        &compiled_patch,
                        &seq,
                    );
                }
            }
            ledger.insert_compiled_patch(
                out_library,
                preset_id.clone(),
                compiled_patch,
                qa.clone(),
            )?;
            report.compiled_accepted += 1;
            if report.compiled_accepted % 25 == 0 {
                ledger.write_manifests(out_library)?;
            }
            if retried && qa.passed {
                report.retried_and_accepted += 1;
            }
            println!(
                "[{}/{}] OK   {} -> '{}' [{} | {:?} | role={}] (ERB={:.2} dB, Cos={:.3}, {:.1}s)",
                idx + 1,
                discovered.len(),
                rel_display,
                unique_name,
                prov.sands_category.as_str(),
                prov.desktop_categories,
                prov.role,
                qa.erb_envelope_db,
                qa.timbre_cosine_sim,
                comp_rep.compile_seconds
            );
            report.items.push(CrawlItemOutcome::Accepted {
                source_path: rel_display,
                preset_id,
                display_name: unique_name,
                sands_category: prov.sands_category.as_str().to_string(),
                role: prov.role,
                desktop_categories: prov.desktop_categories,
                retried,
                compile_seconds: comp_rep.compile_seconds,
                qa,
            });
        } else {
            report.rejected_qa_gate += 1;
            println!(
                "[{}/{}] REJ  {} -> '{}' [{}]: {}",
                idx + 1,
                discovered.len(),
                rel_display,
                unique_name,
                prov.sands_category.as_str(),
                qa.failure_reason.as_deref().unwrap_or("QA gate failed")
            );
            report.items.push(CrawlItemOutcome::RejectedQaGate {
                source_path: rel_display,
                display_name: unique_name,
                sands_category: prov.sands_category.as_str().to_string(),
                qa,
            });
        }
    }

    ledger.write_manifests(out_library)?;
    report.total_catalog_presets = ledger.entries.len();
    let report_json = serde_json::to_string_pretty(&report).map_err(|e| e.to_string())?;
    std::fs::write(out_library.join("crawl-report.json"), report_json)
        .map_err(|e| e.to_string())?;

    Ok(report)
}

fn verify_compiled_on_sequence(
    patch: &PatchSpec,
    sr: f32,
    seq: &MusicalSequence,
    analyzer: &PerceptualAnalyzer,
    target_prep: &crate::loss::PrecomputedTarget,
    gate: QaGateConfig,
) -> QaGateVerdict {
    let clone_oracle = SimulacrumNativeOracle::new(patch.clone());
    match clone_oracle.render(sr, seq.total_frames, &seq.events) {
        Ok(buf) => {
            let finite = buf
                .left
                .iter()
                .chain(&buf.right)
                .all(|x| x.is_finite());
            let rms = buf.rms();
            let peak = buf.peak();
            let metrics = analyzer.compare(target_prep, &buf);
            evaluate_qa_gate(gate, seq.id, &metrics, rms, peak, finite)
        }
        Err(e) => QaGateVerdict {
            passed: false,
            held_out_sequence_id: seq.id.to_string(),
            erb_envelope_db: 99.0,
            multi_res_stft_db: 99.0,
            timbre_cosine_sim: 0.0,
            envelope_correlation: 0.0,
            peak: 0.0,
            rms: 0.0,
            failure_reason: Some(e),
        },
    }
}

fn write_ab_showcase_pair(
    ab_dir: &Path,
    preset_id: &str,
    sr: f32,
    target_buf: &crate::oracle::StereoBuffer,
    compiled_patch: &PatchSpec,
    seq: &MusicalSequence,
) -> Result<(), String> {
    std::fs::create_dir_all(ab_dir).map_err(|e| e.to_string())?;
    let clone_buf =
        SimulacrumNativeOracle::new(compiled_patch.clone()).render(sr, seq.total_frames, &seq.events)?;
    let gap = (0.5 * sr) as usize;
    let mut left = Vec::with_capacity(target_buf.len() + gap + clone_buf.len());
    let mut right = Vec::with_capacity(target_buf.len() + gap + clone_buf.len());
    left.extend_from_slice(&target_buf.left);
    left.resize(left.len() + gap, 0.0);
    left.extend_from_slice(&clone_buf.left);

    right.extend_from_slice(&target_buf.right);
    right.resize(right.len() + gap, 0.0);
    right.extend_from_slice(&clone_buf.right);

    let paired = crate::oracle::StereoBuffer {
        sample_rate: sr,
        left,
        right,
    };
    let stem = preset_id.replace('/', "__");
    paired.write_wav(&ab_dir.join(format!("{stem}_ORIGINAL_then_SIMULACRUM.wav")))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MergeLibrariesReport {
    pub inputs_scanned: usize,
    pub entries_examined: usize,
    pub imported_into_unified: usize,
    pub skipped_exact_source_sha: usize,
    pub skipped_acoustic_duplicate: usize,
    pub disambiguated_same_name: usize,
    pub total_unified_presets: usize,
}

/// Deterministically merges multiple staged per-synth/per-shard libraries into a unified `out_library`,
/// enforcing Tier-1 (`source_sha256`) + Tier-2 (`afp1`) deduplication and same-name disambiguation.
pub fn merge_staged_libraries(
    input_dirs: &[PathBuf],
    out_library: &Path,
    clean_out: bool,
) -> Result<MergeLibrariesReport, String> {
    if clean_out && out_library.exists() {
        std::fs::remove_dir_all(out_library)
            .map_err(|e| format!("Failed cleaning {}: {e}", out_library.display()))?;
    }
    let mut ledger = FoundryCatalogLedger::load_or_create(out_library)?;
    let mut rep = MergeLibrariesReport {
        inputs_scanned: 0,
        entries_examined: 0,
        imported_into_unified: 0,
        skipped_exact_source_sha: 0,
        skipped_acoustic_duplicate: 0,
        disambiguated_same_name: 0,
        total_unified_presets: ledger.entries.len(),
    };

    for dir in input_dirs {
        let manifest_path = dir.join("preset-manifest.json");
        if !manifest_path.exists() {
            continue;
        }
        rep.inputs_scanned += 1;
        let txt = std::fs::read_to_string(&manifest_path)
            .map_err(|e| format!("Failed reading {}: {e}", manifest_path.display()))?;
        let manifest: WebPresetManifest = serde_json::from_str(&txt)
            .map_err(|e| format!("Invalid manifest {}: {e}", manifest_path.display()))?;

        for entry in manifest.presets {
            rep.entries_examined += 1;
            if ledger.find_exact_source_duplicate(&entry.source_sha256).is_some() {
                rep.skipped_exact_source_sha += 1;
                continue;
            }
            if !entry.signature_sha256.is_empty()
                && ledger
                    .find_signature_duplicate(&entry.signature_sha256)
                    .is_some()
            {
                rep.skipped_exact_source_sha += 1;
                continue;
            }
            if ledger
                .find_acoustic_duplicate(&entry.source_synth_hash, &entry.acoustic_fingerprint)
                .is_some()
            {
                rep.skipped_acoustic_duplicate += 1;
                continue;
            }

            let patch_file = dir.join(&entry.patch_path);
            let patch_txt = std::fs::read_to_string(&patch_file)
                .map_err(|e| format!("Missing staged patch {}: {e}", patch_file.display()))?;
            let mut patch: PatchSpec = serde_json::from_str(&patch_txt)
                .map_err(|e| format!("Corrupt staged patch {}: {e}", patch_file.display()))?;

            let Some(prov) = patch.provenance.clone() else {
                continue;
            };
            let base_name = sanitize_public_patch_name(&patch.name);

            let (unique_name, preset_id) = ledger.allocate_unique_name_and_id(
                &prov.source_sha256,
                prov.sands_category,
                &base_name,
                None,
            );
            if unique_name != base_name {
                rep.disambiguated_same_name += 1;
            }
            patch.name = unique_name;

            ledger.insert_compiled_patch(out_library, preset_id, patch, entry.qa_metrics)?;
            rep.imported_into_unified += 1;
        }
    }

    ledger.write_manifests(out_library)?;
    rep.total_unified_presets = ledger.entries.len();
    Ok(rep)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::oracle::SimulacrumNativeOracle;
    use crate::probe::run_active_probes;
    use simulacrum_core::SimulacrumEngine;

    #[test]
    fn two_tier_dedup_catches_byte_and_acoustic_duplicates_and_disambiguates_same_name_distinct_patches() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "simulacrum_catalog_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&tmp_dir);

        // Build two genuinely distinct Serum bass sounds that both happen to be named "Reese"!
        let mut reese_a = SimulacrumEngine::default_patch();
        reese_a.name = "Reese".to_string();
        reese_a.voice_mode = VoiceMode::MonoLegatoAcid;
        reese_a.filter.cutoff_hz = 280.0;

        let mut reese_b = SimulacrumEngine::default_patch();
        reese_b.name = "Reese".to_string();
        reese_b.voice_mode = VoiceMode::Polyphonic;
        reese_b.filter.cutoff_hz = 3800.0;
        reese_b.amp_env.attack_ms = 140.0;

        let session_a =
            run_active_probes(&SimulacrumNativeOracle::new(reese_a.clone()), 48_000.0).unwrap();
        // Simulate re-saving `reese_a` in a different wrapper container (.vstpreset vs .fxp):
        // different raw wrapper bytes, IDENTICAL audio!
        let fxp_bytes_a1 = b"FXP_WRAPPER_V1::reese_a_payload";
        let vstpreset_bytes_a2 = b"VSTPRESET_WRAPPER_V2::reese_a_payload_resaved";
        let fxp_bytes_b = b"FXP_WRAPPER_V1::reese_b_completely_different_sound";

        let mut ledger = FoundryCatalogLedger::load_or_create(&tmp_dir).unwrap();

        // 1. Import Reese A (Pack Alpha)
        let sha_a1 = compute_source_preset_sha256("Xfer Serum.vst3", fxp_bytes_a1);
        assert!(ledger.find_exact_source_duplicate(&sha_a1).is_none());
        let afp_a1 = compute_acoustic_fingerprint(&session_a);
        assert!(ledger.find_acoustic_duplicate("Serum", &afp_a1).is_none());

        let cat_a = classify_sands_category("Polysynth", "Serum/BA - Alpha", "Reese", &session_a.forensics);
        assert_eq!(cat_a, SandsPresetCategory::Basses);
        let (name_a, id_a) = ledger.allocate_unique_name_and_id(&sha_a1, cat_a, "Reese", Some("Pack Alpha"));
        assert_eq!(name_a, "Reese");
        assert!(id_a.starts_with("sim_"), "expected obfuscated sim_ hash id, got {id_a}");
        reese_a.name = name_a;
        attach_sands_provenance(
            &mut reese_a,
            "Serum",
            "Polysynth",
            "Serum/BA - Alpha",
            "Reese",
            fxp_bytes_a1,
            &session_a,
        );
        let verdict = QaGateVerdict {
            passed: true,
            held_out_sequence_id: "acid_303_sequence".to_string(),
            erb_envelope_db: 2.1,
            multi_res_stft_db: 0.8,
            timbre_cosine_sim: 0.99,
            envelope_correlation: 0.94,
            peak: 0.82,
            rms: 0.14,
            failure_reason: None,
        };
        ledger
            .insert_compiled_patch(&tmp_dir, id_a.clone(), reese_a.clone(), verdict.clone())
            .unwrap();
        ledger.write_manifests(&tmp_dir).unwrap();

        // 2. Reload ledger from disk (simulating a second import session weeks later!)
        let mut ledger2 = FoundryCatalogLedger::load_or_create(&tmp_dir).unwrap();

        // 2a. Tier-1 pre-probe skip catches exact same preset bytes even if moved to a new folder/category!
        let sha_a1_reimport = compute_source_preset_sha256("serum", fxp_bytes_a1);
        assert_eq!(
            ledger2.find_exact_source_duplicate(&sha_a1_reimport),
            Some(id_a.as_str())
        );

        // 2b. Tier-2 post-probe skip catches `vstpreset_bytes_a2` (different wrapper bytes, identical sound!)
        let sha_a2 = compute_source_preset_sha256("serum", vstpreset_bytes_a2);
        assert!(ledger2.find_exact_source_duplicate(&sha_a2).is_none());
        let session_a_resaved =
            run_active_probes(&SimulacrumNativeOracle::new(reese_a), 48_000.0).unwrap();
        let afp_a2 = compute_acoustic_fingerprint(&session_a_resaved);
        let dup = ledger2.find_acoustic_duplicate("Serum", &afp_a2);
        assert!(dup.is_some(), "expected Tier-2 acoustic fingerprint match");
        assert_eq!(dup.unwrap().0, id_a.as_str());

        // 2c. Genuinely DIFFERENT Serum patch also named "Reese" in "Basses" is NOT falsely dropped —
        //     it is kept and disambiguated to "Reese (Pack Beta)"!
        let session_b =
            run_active_probes(&SimulacrumNativeOracle::new(reese_b.clone()), 48_000.0).unwrap();
        let afp_b = compute_acoustic_fingerprint(&session_b);
        assert!(
            ledger2.find_acoustic_duplicate("Serum", &afp_b).is_none(),
            "distinct patch must not collide acoustically"
        );
        let sha_b = compute_source_preset_sha256("Serum", fxp_bytes_b);
        let (name_b, id_b) = ledger2.allocate_unique_name_and_id(
            &sha_b,
            SandsPresetCategory::Basses,
            "Reese",
            Some("Pack Beta"),
        );
        assert_eq!(name_b, "Reese (Pack Beta)");
        assert_ne!(id_a, id_b);
        reese_b.name = name_b;
        attach_sands_provenance(
            &mut reese_b,
            "Serum",
            "Basses",
            "Serum/Pack Beta",
            "Reese",
            fxp_bytes_b,
            &session_b,
        );
        ledger2
            .insert_compiled_patch(&tmp_dir, id_b, reese_b, verdict)
            .unwrap();
        ledger2.write_manifests(&tmp_dir).unwrap();

        assert_eq!(ledger2.entries.len(), 2);
        let manifest_txt = std::fs::read_to_string(tmp_dir.join("preset-manifest.json")).unwrap();
        let desktop_txt =
            std::fs::read_to_string(tmp_dir.join("desktop-category-manifest.json")).unwrap();
        assert!(
            !manifest_txt.to_ascii_lowercase().contains("serum"),
            "manifest must never expose source synth name"
        );
        assert!(
            !desktop_txt.to_ascii_lowercase().contains("serum"),
            "desktop manifest must never expose source synth name"
        );
        for entry in std::fs::read_dir(tmp_dir.join("patches")).unwrap() {
            let path = entry.unwrap().path();
            let fname = path.file_name().unwrap().to_string_lossy().to_ascii_lowercase();
            assert!(!fname.contains("serum"), "patch filename must be obfuscated: {fname}");
            let body = std::fs::read_to_string(&path).unwrap().to_ascii_lowercase();
            assert!(!body.contains("serum"), "patch JSON must never expose source synth name");
        }

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn batch_crawler_end_to_end_incremental_reimport_and_same_name_disambiguation() {
        let root = std::env::temp_dir().join(format!(
            "simulacrum_crawl_e2e_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        let bank_dir = root.join("serum_banks");
        let out_lib = root.join("library");
        std::fs::create_dir_all(bank_dir.join("Pack-Alpha")).unwrap();
        std::fs::create_dir_all(bank_dir.join("Pack-Beta")).unwrap();
        std::fs::create_dir_all(bank_dir.join("Pack-Gamma")).unwrap();

        let mut p1 = SimulacrumEngine::default_patch();
        p1.name = "BA Reese".to_string();
        p1.voice_mode = VoiceMode::MonoLegatoAcid;
        p1.filter.cutoff_hz = 310.0;
        let p1_bytes = serde_json::to_vec(&p1).unwrap();

        let mut p2_distinct = SimulacrumEngine::default_patch();
        p2_distinct.name = "BA Reese".to_string(); // Same name, totally different sound!
        p2_distinct.voice_mode = VoiceMode::Polyphonic;
        p2_distinct.filter.cutoff_hz = 4200.0;
        p2_distinct.amp_env.attack_ms = 120.0;
        let p2_bytes = serde_json::to_vec(&p2_distinct).unwrap();

        // Pretty-printed re-serialized copy of `p1`: different raw file bytes (`source_sha256` differs),
        // but renders identical audio -> must be caught by Tier-2 `acoustic_fingerprint` BEFORE CMA-ES!
        let p1_pretty_resaved = serde_json::to_vec_pretty(&p1).unwrap();
        assert_ne!(p1_bytes, p1_pretty_resaved);

        std::fs::write(bank_dir.join("Pack-Alpha/01_reese.json"), &p1_bytes).unwrap();
        std::fs::write(bank_dir.join("Pack-Beta/02_reese_copy.json"), &p1_bytes).unwrap(); // Tier-1 byte dup
        std::fs::write(bank_dir.join("Pack-Beta/03_reese_distinct.json"), &p2_bytes).unwrap(); // Distinct same-name
        std::fs::write(
            bank_dir.join("Pack-Gamma/04_reese_resaved_wrapper.json"),
            &p1_pretty_resaved,
        )
        .unwrap(); // Tier-2 acoustic dup

        let opts = CrawlOptions {
            synth_name: "Xfer Serum".to_string(),
            sample_rate: 48_000.0,
            generations: 1, // Fast debug-mode unit-test fit
            limit: None,
            shard_index: 0,
            shard_count: 1,
            force_recompile: false,
            keep_rejected: false,
            qa_gate: QaGateConfig {
                max_erb_db: 12.0,
                min_cosine_sim: 0.80,
                ..Default::default()
            },
            showcase_ab_dir: None,
            showcase_max: 0,
        };
        let exts = vec!["json".to_string()];

        // Pass 1: crawls all 4 files -> compiles 2 distinct patches, skips 1 by Tier-1 bytes & 1 by Tier-2 audio!
        let rep1 = crawl_preset_bank(&bank_dir, &out_lib, &exts, &opts, |_meta, bytes| {
            let spec: PatchSpec = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
            Ok(Box::new(SimulacrumNativeOracle::new(spec)))
        })
        .unwrap();

        assert_eq!(rep1.discovered_files, 4);
        assert_eq!(rep1.compiled_accepted, 2);
        assert_eq!(rep1.skipped_exact_source_sha, 1);
        assert_eq!(rep1.skipped_acoustic_duplicate, 1);
        assert_eq!(rep1.disambiguated_same_name, 1);
        assert_eq!(rep1.total_catalog_presets, 2);

        // Pass 2 (re-import later): both accepted patches are already in the ledger (plus the byte copy = 3 Tier-1 skips,
        // and the resaved wrapper = 1 Tier-2 skip) -> 0 new compilations!
        let rep2 = crawl_preset_bank(&bank_dir, &out_lib, &exts, &opts, |_meta, bytes| {
            let spec: PatchSpec = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
            Ok(Box::new(SimulacrumNativeOracle::new(spec)))
        })
        .unwrap();
        assert_eq!(rep2.compiled_accepted, 0);
        assert_eq!(rep2.skipped_exact_source_sha, 3);
        assert_eq!(rep2.skipped_acoustic_duplicate, 1);
        assert_eq!(rep2.total_catalog_presets, 2);

        let _ = std::fs::remove_dir_all(&root);
    }
}
