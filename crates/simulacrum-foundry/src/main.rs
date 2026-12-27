use std::path::{Path, PathBuf};

use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use simulacrum_core::SimulacrumEngine;
use simulacrum_foundry::{
    compiler::{compile_patch_from_probes, CompilationReport, CompilerConfig},
    loss::{PerceptualAnalyzer, PerceptualMetrics},
    oracle::{CommandPluginOracle, SimulacrumNativeOracle, TargetOracle, WebAbiSharedLibOracle},
    probe::{run_active_probes, ProbeForensics},
    sequences::{
        acid_bassline_sequence, expressive_keys_phrase, poly_chord_progression, MusicalSequence,
    },
};

#[derive(Parser)]
#[command(
    name = "simulacrum",
    about = "Inverse Synth Compiler & Validation Foundry for Signals & Sorcery Lab"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Probe an external synth patch and compile a tailored Simulacrum PatchSpec JSON.
    Compile {
        /// Display name for the compiled PatchSpec.
        #[arg(long)]
        name: String,
        /// Musical category (Bass, Keys, Bell, Brass, Pad, Lead, Pluck).
        #[arg(long, default_value = "Synth")]
        category: String,
        /// Path to a WEB_INSTRUMENT_ABI_V1 shared library (.so on Linux, .dylib on macOS).
        #[arg(long)]
        oracle_lib: Option<PathBuf>,
        /// Preset file passed to `wasm_synth_load_preset` (.fxp, .dx7, .syx, .json).
        #[arg(long)]
        preset: Option<PathBuf>,
        /// Optional external host command (e.g. Summoner or pedalboard wrapper on macOS).
        #[arg(long)]
        oracle_cmd: Option<PathBuf>,
        /// Output path for the compiled Simulacrum `PatchSpec` (.json).
        #[arg(long)]
        out_patch: PathBuf,
        /// Optional directory to write held-out musical A/B WAV renders.
        #[arg(long)]
        out_renders: Option<PathBuf>,
        /// Optimization generations per candidate topology.
        #[arg(long, default_value_t = 18)]
        generations: usize,
    },

    /// Run the full multi-synth cross-architecture validation benchmark (Open303 + MSFA DX7 + OB-Xf).
    Benchmark {
        /// Directory containing built oracle shared libraries & factory presets (`target/oracles`).
        #[arg(long, default_value = "target/oracles")]
        oracles_dir: PathBuf,
        /// Output directory for compiled `PatchSpec` presets.
        #[arg(long, default_value = "patches")]
        patches_dir: PathBuf,
        /// Output directory for held-out A/B WAV files & JSON/Markdown reports.
        #[arg(long, default_value = "target/validation")]
        report_dir: PathBuf,
        /// Optimization generations per candidate topology.
        #[arg(long, default_value_t = 18)]
        generations: usize,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BenchmarkEntryReport {
    pub id: String,
    pub source_engine: String,
    pub target_preset_label: String,
    pub held_out_sequence_id: String,
    pub chosen_topology: String,
    pub detected_voice_mode: String,
    pub residual_mutations: Vec<String>,
    pub compile_seconds: f32,
    pub patch_json_bytes: usize,
    /// Untrained default Init-Saw baseline metrics on the held-out sequence.
    pub init_baseline_held_out: PerceptualMetrics,
    /// Compiled Simulacrum patch metrics (loaded via `libsimulacrum_abi` FFI!) on the held-out sequence.
    pub compiled_held_out: PerceptualMetrics,
    pub stft_improvement_db: f32,
    pub erb_improvement_db: f32,
    pub forensics_summary: ForensicsBrief,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct ForensicsBrief {
    pub harmonicity: f32,
    pub odd_even_ratio: f32,
    pub glide_ms: f32,
    pub accent_jump: f32,
    pub stereo_width: f32,
    pub sustain_centroid_hz: f32,
}

fn shared_lib_ext() -> &'static str {
    if cfg!(target_os = "macos") {
        "dylib"
    } else if cfg!(target_os = "windows") {
        "dll"
    } else {
        "so"
    }
}

fn main() -> Result<(), String> {
    let cli = Cli::parse();
    let sample_rate = 48_000.0f32;

    match cli.command {
        Commands::Compile {
            name,
            category,
            oracle_lib,
            preset,
            oracle_cmd,
            out_patch,
            out_renders,
            generations,
        } => {
            let oracle: Box<dyn TargetOracle> = if let Some(lib_path) = oracle_lib {
                let bytes = match preset {
                    Some(p) => std::fs::read(&p)
                        .map_err(|e| format!("Failed reading preset {}: {e}", p.display()))?,
                    None => Vec::new(),
                };
                Box::new(WebAbiSharedLibOracle::load(&name, &lib_path, bytes, None)?)
            } else if let Some(cmd_path) = oracle_cmd {
                let mut args = Vec::new();
                if let Some(p) = preset {
                    args.push(p.to_string_lossy().into_owned());
                }
                Box::new(CommandPluginOracle {
                    label: name.clone(),
                    program: cmd_path,
                    extra_args: args,
                })
            } else {
                return Err("Specify either --oracle-lib or --oracle-cmd".to_string());
            };

            println!("==> Probing target patch '{}'...", oracle.name());
            let session = run_active_probes(oracle.as_ref(), sample_rate)?;
            println!(
                "    Detected mode={:?}, glide={:.1}ms, harmonicity={:.2}, odd/even={:.2}, accent={:.2}, width={:.2}",
                session.forensics.detected_voice_mode,
                session.forensics.estimated_glide_ms,
                session.forensics.harmonicity_ratio,
                session.forensics.odd_even_ratio,
                session.forensics.accent_jump_score,
                session.forensics.stereo_width
            );

            let cfg = CompilerConfig {
                generations,
                population: 16,
                polish_steps: 2,
            };
            println!("==> Inverse-compiling custom Simulacrum PatchSpec...");
            let (patch, report) = compile_patch_from_probes(&name, &category, &session, cfg);
            if let Some(parent) = out_patch.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let json = serde_json::to_string_pretty(&patch).map_err(|e| e.to_string())?;
            std::fs::write(&out_patch, &json).map_err(|e| e.to_string())?;
            println!(
                "==> Wrote {} ({} bytes, topology={}, train ERB={:.2} dB, STFT={:.2} dB in {:.1}s)",
                out_patch.display(),
                json.len(),
                report.chosen_topology,
                report.final_train_metrics.erb_envelope_db,
                report.final_train_metrics.multi_res_stft_db,
                report.compile_seconds
            );

            if let Some(render_dir) = out_renders {
                let seq = pick_held_out_sequence(&category, &session.forensics, sample_rate);
                let target_wav = oracle.render(sample_rate, seq.total_frames, &seq.events)?;
                let clone_oracle = SimulacrumNativeOracle::new(patch);
                let clone_wav = clone_oracle.render(sample_rate, seq.total_frames, &seq.events)?;
                target_wav.write_wav(&render_dir.join("target_held_out.wav"))?;
                clone_wav.write_wav(&render_dir.join("simulacrum_held_out.wav"))?;
                let analyzer = PerceptualAnalyzer::new(sample_rate);
                let prep = analyzer.prepare_target(&target_wav);
                let metrics = analyzer.compare(&prep, &clone_wav);
                println!(
                    "==> Held-out sequence '{}': ERB={:.2} dB, STFT={:.2} dB, CosineSim={:.3}, EnvCorr={:.3}",
                    seq.id,
                    metrics.erb_envelope_db,
                    metrics.multi_res_stft_db,
                    metrics.timbre_cosine_sim,
                    metrics.envelope_correlation
                );
            }
            Ok(())
        }

        Commands::Benchmark {
            oracles_dir,
            patches_dir,
            report_dir,
            generations,
        } => run_benchmark(
            &oracles_dir,
            &patches_dir,
            &report_dir,
            sample_rate,
            generations,
        ),
    }
}

fn pick_held_out_sequence(
    category: &str,
    forensics: &ProbeForensics,
    sr: f32,
) -> MusicalSequence {
    if forensics.detected_voice_mode == simulacrum_core::VoiceMode::MonoLegatoAcid
        || category.eq_ignore_ascii_case("Acid")
    {
        acid_bassline_sequence(sr)
    } else if category.eq_ignore_ascii_case("Pad") || category.eq_ignore_ascii_case("Brass") {
        poly_chord_progression(sr)
    } else {
        expressive_keys_phrase(sr)
    }
}

struct TargetSpec<'a> {
    id: &'a str,
    simulacrum_name: &'a str,
    category: &'a str,
    engine_label: &'a str,
    lib_stem: &'a str,
    preset_rel_path: &'a str,
}

fn run_benchmark(
    oracles_dir: &Path,
    patches_dir: &Path,
    report_dir: &Path,
    sr: f32,
    generations: usize,
) -> Result<(), String> {
    let ext = shared_lib_ext();
    std::fs::create_dir_all(patches_dir).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(report_dir.join("audio")).map_err(|e| e.to_string())?;

    // Locate compiled `libsimulacrum_abi` shared library so final verification runs through the real C ABI!
    let sim_abi_candidates = [
        PathBuf::from(format!("target/release/libsimulacrum_abi.{ext}")),
        PathBuf::from(format!("target/debug/libsimulacrum_abi.{ext}")),
    ];
    let sim_abi_lib = sim_abi_candidates
        .iter()
        .find(|p| p.exists())
        .cloned();

    let targets: &[TargetSpec] = &[
        // --- Family 1: Open303 (TB-303 Diode-Ladder Acid Engine) ---
        TargetSpec {
            id: "01_acid_saw_1987",
            simulacrum_name: "Silver Acid Saw",
            category: "Acid",
            engine_label: "Open303 (C++ Diode-Ladder Acid)",
            lib_stem: "libopen303_oracle",
            preset_rel_path: "presets/open303/acid-classic/phuture-1987-saw.json",
        },
        TargetSpec {
            id: "02_acid_hollow_square",
            simulacrum_name: "Hollow Box Pulse",
            category: "Acid",
            engine_label: "Open303 (C++ Diode-Ladder Acid)",
            lib_stem: "libopen303_oracle",
            preset_rel_path: "presets/open303/acid-classic/silver-box-hollow-square.json",
        },
        TargetSpec {
            id: "03_acid_overdrive_screamer",
            simulacrum_name: "Overdriven Warehouse Acid",
            category: "Acid",
            engine_label: "Open303 (C++ Diode-Ladder Acid)",
            lib_stem: "libopen303_oracle",
            preset_rel_path: "presets/open303/overdriven-acid/rave-distortion-screamer.json",
        },
        // --- Family 2: MSFA (6-Operator Digital FM Engine) ---
        TargetSpec {
            id: "04_fm_crystal_tines_ep",
            simulacrum_name: "Luminous FM Tines",
            category: "Keys",
            engine_label: "MSFA (C++ 6-Op FM)",
            lib_stem: "libmsfa_oracle",
            preset_rel_path: "presets/msfa/patches_factory/E. Pianos/Crystal Tines.dx7",
        },
        TargetSpec {
            id: "05_fm_tubular_chime",
            simulacrum_name: "Astral Chime Bell",
            category: "Bell",
            engine_label: "MSFA (C++ 6-Op FM)",
            lib_stem: "libmsfa_oracle",
            preset_rel_path: "presets/msfa/patches_factory/Bells & Mallets/Tubular Chime.dx7",
        },
        TargetSpec {
            id: "06_fm_slap_bass",
            simulacrum_name: "Iron Snap FM Bass",
            category: "Bass",
            engine_label: "MSFA (C++ 6-Op FM)",
            lib_stem: "libmsfa_oracle",
            preset_rel_path: "presets/msfa/patches_factory/FM Basses/Slap Snap Bass.dx7",
        },
        // --- Family 3: OB-Xf (Polyphonic Virtual-Analog Subtractive Engine) ---
        TargetSpec {
            id: "07_obxf_analog_brass",
            simulacrum_name: "Gilded Poly Brass",
            category: "Brass",
            engine_label: "OB-Xf (C++ Poly Analog)",
            lib_stem: "libobxf_oracle",
            preset_rel_path: "presets/obxf/J60 Brass.fxp",
        },
        TargetSpec {
            id: "08_obxf_synthy_ensemble",
            simulacrum_name: "Velvet Analog Ensemble",
            category: "Pad",
            engine_label: "OB-Xf (C++ Poly Analog)",
            lib_stem: "libobxf_oracle",
            preset_rel_path: "presets/obxf/Gentle Synthy Ensemble.fxp",
        },
        TargetSpec {
            id: "09_obxf_analog_marimba",
            simulacrum_name: "Resonant Wood Pluck",
            category: "Pluck",
            engine_label: "OB-Xf (C++ Poly Analog)",
            lib_stem: "libobxf_oracle",
            preset_rel_path: "presets/obxf/013 Marimba.fxp",
        },
    ];

    let analyzer = PerceptualAnalyzer::new(sr);
    let cfg = CompilerConfig {
        generations,
        population: 16,
        polish_steps: 2,
    };

    let mut entries = Vec::new();

    println!(
        "====================================================================================="
    );
    println!(
        " SIMULACRUM PATCH FOUNDRY — CROSS-SYNTH BLIND PROBE & HELD-OUT SEQUENCE BENCHMARK"
    );
    println!(
        "====================================================================================="
    );

    for t in targets {
        let lib_path = oracles_dir.join(format!("{}.{ext}", t.lib_stem));
        let preset_path = oracles_dir.join(t.preset_rel_path);
        if !lib_path.exists() || !preset_path.exists() {
            return Err(format!(
                "Missing oracle or preset: {} / {} (run ./scripts/build-oracles.sh first)",
                lib_path.display(),
                preset_path.display()
            ));
        }
        let preset_bytes = std::fs::read(&preset_path)
            .map_err(|e| format!("Failed reading {}: {e}", preset_path.display()))?;

        let target_oracle =
            WebAbiSharedLibOracle::load(t.id, &lib_path, preset_bytes, None)?;

        println!("\n--> [{}] Target: {} :: {}", t.id, t.engine_label, t.preset_rel_path);
        let session = run_active_probes(&target_oracle, sr)?;
        println!(
            "    Forensics: mode={:?}, glide={:.1}ms, harm={:.2}, odd/even={:.2}, accent={:.2}, centroid={:.0}Hz, width={:.2}",
            session.forensics.detected_voice_mode,
            session.forensics.estimated_glide_ms,
            session.forensics.harmonicity_ratio,
            session.forensics.odd_even_ratio,
            session.forensics.accent_jump_score,
            session.forensics.sustain_centroid_hz,
            session.forensics.stereo_width
        );

        let (compiled_patch, comp_rep): (_, CompilationReport) =
            compile_patch_from_probes(t.simulacrum_name, t.category, &session, cfg);

        let patch_json = serde_json::to_vec_pretty(&compiled_patch).map_err(|e| e.to_string())?;
        let patch_file = patches_dir.join(format!("{}.json", t.id));
        std::fs::write(&patch_file, &patch_json).map_err(|e| e.to_string())?;

        // Evaluate strictly on a HELD-OUT musical MIDI sequence!
        let seq = pick_held_out_sequence(t.category, &session.forensics, sr);
        let target_seq_audio = target_oracle.render(sr, seq.total_frames, &seq.events)?;
        let target_seq_prep = analyzer.prepare_target(&target_seq_audio);

        // Baseline: loudness-matched default Init-Saw patch
        let mut init_patch = SimulacrumEngine::default_patch();
        let init_probe = SimulacrumNativeOracle::new(init_patch.clone())
            .render(sr, seq.total_frames, &seq.events)?;
        if init_probe.rms() > 1e-4 {
            init_patch.master_gain =
                (0.45 * (target_seq_audio.rms() / init_probe.rms())).clamp(0.03, 3.0);
        }
        let init_audio =
            SimulacrumNativeOracle::new(init_patch).render(sr, seq.total_frames, &seq.events)?;
        let init_metrics = analyzer.compare(&target_seq_prep, &init_audio);

        // Compiled Simulacrum patch rendered through the REAL `WEB_INSTRUMENT_ABI_V1` FFI library if present!
        let clone_audio = if let Some(ref abi_so) = sim_abi_lib {
            let abi_oracle =
                WebAbiSharedLibOracle::load(t.simulacrum_name, abi_so, patch_json.clone(), None)?;
            abi_oracle.render(sr, seq.total_frames, &seq.events)?
        } else {
            SimulacrumNativeOracle::new(compiled_patch.clone())
                .render(sr, seq.total_frames, &seq.events)?
        };
        let clone_metrics = analyzer.compare(&target_seq_prep, &clone_audio);

        target_seq_audio.write_wav(&report_dir.join("audio").join(format!("{}_target.wav", t.id)))?;
        clone_audio.write_wav(&report_dir.join("audio").join(format!("{}_simulacrum.wav", t.id)))?;

        let stft_imp = init_metrics.multi_res_stft_db - clone_metrics.multi_res_stft_db;
        let erb_imp = init_metrics.erb_envelope_db - clone_metrics.erb_envelope_db;

        println!(
            "    Compiled Topology: {} (in {:.1}s, {} B JSON) | Mutations: {:?}",
            comp_rep.chosen_topology,
            comp_rep.compile_seconds,
            patch_json.len(),
            comp_rep.residual_mutations_applied
        );
        println!(
            "    Held-Out [{}]:\n      Init Baseline -> ERB {:5.2} dB | MR-STFT {:5.2} dB | TimbreCos {:.3} | EnvCorr {:.3}\n      Simulacrum    -> ERB {:5.2} dB | MR-STFT {:5.2} dB | TimbreCos {:.3} | EnvCorr {:.3}  (ΔSTFT {:+.2} dB, ΔERB {:+.2} dB)",
            seq.id,
            init_metrics.erb_envelope_db,
            init_metrics.multi_res_stft_db,
            init_metrics.timbre_cosine_sim,
            init_metrics.envelope_correlation,
            clone_metrics.erb_envelope_db,
            clone_metrics.multi_res_stft_db,
            clone_metrics.timbre_cosine_sim,
            clone_metrics.envelope_correlation,
            -stft_imp,
            -erb_imp
        );

        entries.push(BenchmarkEntryReport {
            id: t.id.to_string(),
            source_engine: t.engine_label.to_string(),
            target_preset_label: t.preset_rel_path.to_string(),
            held_out_sequence_id: seq.id.to_string(),
            chosen_topology: comp_rep.chosen_topology,
            detected_voice_mode: format!("{:?}", session.forensics.detected_voice_mode),
            residual_mutations: comp_rep.residual_mutations_applied,
            compile_seconds: comp_rep.compile_seconds,
            patch_json_bytes: patch_json.len(),
            init_baseline_held_out: init_metrics,
            compiled_held_out: clone_metrics,
            stft_improvement_db: stft_imp,
            erb_improvement_db: erb_imp,
            forensics_summary: ForensicsBrief {
                harmonicity: session.forensics.harmonicity_ratio,
                odd_even_ratio: session.forensics.odd_even_ratio,
                glide_ms: session.forensics.estimated_glide_ms,
                accent_jump: session.forensics.accent_jump_score,
                stereo_width: session.forensics.stereo_width,
                sustain_centroid_hz: session.forensics.sustain_centroid_hz,
            },
        });
    }

    let report_json = serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())?;
    std::fs::write(report_dir.join("benchmark_report.json"), &report_json)
        .map_err(|e| e.to_string())?;

    let md = format_markdown_report(&entries);
    std::fs::write(report_dir.join("VALIDATION_REPORT.md"), &md).map_err(|e| e.to_string())?;

    println!("\n==> Saved full benchmark report to {}/VALIDATION_REPORT.md", report_dir.display());
    Ok(())
}

fn format_markdown_report(entries: &[BenchmarkEntryReport]) -> String {
    let mut out = String::new();
    out.push_str("# Simulacrum Cross-Synth Validation Report\n\n");
    out.push_str("Evaluated strictly on **held-out multi-bar musical MIDI sequences** (never seen during active probing or optimization) through the `WEB_INSTRUMENT_ABI_V1` (`0x46574901`) binary interface.\n\n");
    out.push_str("| Patch ID | Source Synth Engine | Synthesized Topology | Voice Mode | Held-Out Sequence | Init MR-STFT (dB) | Simulacrum MR-STFT (dB) | ERB Env (dB) | Timbre Cosine | Env Corr | Patch Size |\n");
    out.push_str("| :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n");

    let n = entries.len().max(1) as f32;
    let mut sum_init_stft = 0.0f32;
    let mut sum_sim_stft = 0.0f32;
    let mut sum_sim_erb = 0.0f32;
    let mut sum_cos = 0.0f32;
    let mut sum_env = 0.0f32;

    for e in entries {
        sum_init_stft += e.init_baseline_held_out.multi_res_stft_db;
        sum_sim_stft += e.compiled_held_out.multi_res_stft_db;
        sum_sim_erb += e.compiled_held_out.erb_envelope_db;
        sum_cos += e.compiled_held_out.timbre_cosine_sim;
        sum_env += e.compiled_held_out.envelope_correlation;

        out.push_str(&format!(
            "| `{}` | {} | `{}` | `{}` | `{}` | {:.2} | **{:.2}** | **{:.2}** | **{:.3}** | **{:.3}** | {:.1} KB |\n",
            e.id,
            e.source_engine,
            e.chosen_topology,
            e.detected_voice_mode,
            e.held_out_sequence_id,
            e.init_baseline_held_out.multi_res_stft_db,
            e.compiled_held_out.multi_res_stft_db,
            e.compiled_held_out.erb_envelope_db,
            e.compiled_held_out.timbre_cosine_sim,
            e.compiled_held_out.envelope_correlation,
            e.patch_json_bytes as f32 / 1024.0,
        ));
    }

    out.push_str(&format!(
        "| **AVERAGE** | *3 C++ Synth Families* | *Inverse-Compiled* | *Auto* | *Held-Out MIDI* | {:.2} | **{:.2}** | **{:.2}** | **{:.3}** | **{:.3}** | — |\n",
        sum_init_stft / n,
        sum_sim_stft / n,
        sum_sim_erb / n,
        sum_cos / n,
        sum_env / n,
    ));
    out
}
