use std::path::{Path, PathBuf};
use std::sync::Arc;

use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use simulacrum_core::{PatchSpec, SimulacrumEngine};
use simulacrum_foundry::{
    catalog::{
        attach_sands_provenance, classify_sands_category, crawl_preset_bank,
        merge_staged_libraries, pick_validation_sequence, CrawlOptions, QaGateConfig,
    },
    compiler::{compile_patch_from_probes, CompilationReport, CompilerConfig},
    loss::{PerceptualAnalyzer, PerceptualMetrics},
    oracle::{CommandPluginOracle, SimulacrumNativeOracle, TargetOracle, WebAbiSharedLibOracle},
    probe::run_active_probes,
    sequences::{acid_bassline_sequence, expressive_keys_phrase, poly_chord_progression},
    vst3_daemon::{unwrap_preset_for_vst3, BoundVst3Oracle, Vst3DaemonPool},
};

#[derive(Parser)]
#[command(
    name = "simulacrum",
    about = "Inverse Synth Compiler & Batch Patch Foundry for Signals & Sorcery Lab"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Probe an external synth patch and compile a tailored Simulacrum PatchSpec JSON
    /// mapped to Signals & Sorcery's 24/44 official preset categories and two-tier dedup signatures.
    Compile {
        /// Display name for the compiled PatchSpec.
        #[arg(long)]
        name: String,
        /// Source synthesizer name (e.g. "Serum", "Surge XT", "Diva", "Open303").
        #[arg(long, default_value = "External Synth")]
        synth: String,
        /// Raw musical category hint (automatically mapped to S&S OFFICIAL_PRESET_CATEGORIES).
        #[arg(long, default_value = "Synth")]
        category: String,
        /// Path to a WEB_INSTRUMENT_ABI_V1 shared library (.so on Linux, .dylib on macOS).
        #[arg(long)]
        oracle_lib: Option<PathBuf>,
        /// Direct macOS `.vst3` instrument bundle hosted via native `simulacrum-vst3-daemon`
        /// (supports `.fxp`, `.h2p`, `.vital`, `.nksf`, `.vstpreset`).
        #[arg(long)]
        vst3: Option<PathBuf>,
        /// Path to `simulacrum-vst3-daemon` executable when using `--vst3`.
        #[arg(long, default_value = "target/oracles/simulacrum-vst3-daemon")]
        vst3_daemon_bin: PathBuf,
        /// Preset file passed to the target synth (.fxp, .h2p, .vital, .nksf, .vstpreset, .dx7, .syx, .json) or `Plugin.vst3::preset.fxp`.
        #[arg(long)]
        preset: Option<PathBuf>,
        /// Optional external host command (e.g. Summoner or `./scripts/pedalboard_vst_oracle.py` on macOS).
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

    /// Render any compiled Simulacrum `PatchSpec` JSON to a 48 kHz stereo WAV file for instant auditioning.
    Render {
        /// Path to a compiled Simulacrum `PatchSpec` JSON (e.g. `library/patches/sim_000f3c875e9131fd.json`).
        #[arg(long)]
        patch: PathBuf,
        /// Output stereo WAV file path (e.g. `target/audition.wav`).
        #[arg(long)]
        out: PathBuf,
        /// Musical test phrase (`auto`, `bass`, `chords`, `keys`). `auto` picks based on the patch's voice mode & category.
        #[arg(long, default_value = "auto")]
        phrase: String,
    },

    /// Unattended batch patch foundry crawler: recursively imports presets from a folder,
    /// skips duplicates via two-tier signatures (`source_sha256` + `afp1` acoustic fingerprint),
    /// maps to S&S 24/44 official preset categories, gates on held-out musical sequences,
    /// and emits Web Lab `preset-manifest.json` + Desktop `desktop-category-manifest.json`.
    Crawl {
        /// Human-readable source synthesizer name (e.g. "Serum", "Diva", "Surge XT", "OB-Xf", "MSFA DX7").
        #[arg(long)]
        synth: String,
        /// Folder (or single preset file) to crawl recursively for presets.
        #[arg(long)]
        bank_dir: PathBuf,
        /// Output library directory (receives `patches/*.json`, `preset-manifest.json`, `desktop-category-manifest.json`).
        #[arg(long)]
        out_library: PathBuf,
        /// Path to a WEB_INSTRUMENT_ABI_V1 shared library (.dylib / .so).
        #[arg(long)]
        oracle_lib: Option<PathBuf>,
        /// Direct macOS `.vst3` instrument bundle path hosted via persistent native `simulacrum-vst3-daemon`
        /// (supports `.fxp`, `.h2p`, `.vital`, `.nksf`, `.vstpreset`).
        #[arg(long)]
        vst3: Option<PathBuf>,
        /// Path to `simulacrum-vst3-daemon` executable when using `--vst3`.
        #[arg(long, default_value = "target/oracles/simulacrum-vst3-daemon")]
        vst3_daemon_bin: PathBuf,
        /// External VST3/AudioUnit host bridge executable (e.g. `./scripts/pedalboard_vst_oracle.py`).
        #[arg(long)]
        oracle_cmd: Option<PathBuf>,
        /// Installed desktop plugin bundle path when using `--oracle-cmd` (e.g. `/Library/Audio/Plug-Ins/VST3/Serum.vst3`).
        #[arg(long)]
        plugin: Option<PathBuf>,
        /// Comma-separated preset file extensions to include.
        #[arg(long, default_value = "fxp,dx7,syx,vstpreset,vital,h2p,nksf,obxf,json")]
        extensions: String,
        /// Optional cap on number of discovered files to process in this run.
        #[arg(long)]
        limit: Option<usize>,
        /// Zero-based worker shard index when parallelizing a large bank across multiple daemons (`0..shard_count`).
        #[arg(long, default_value_t = 0)]
        shard_index: usize,
        /// Total worker shards (`1` = process all files).
        #[arg(long, default_value_t = 1)]
        shard_count: usize,
        /// Optimization generations per candidate topology.
        #[arg(long, default_value_t = 14)]
        generations: usize,
        /// QA gate: maximum allowed held-out Log-ERB perceptual error (dB).
        #[arg(long, default_value_t = 8.5)]
        max_erb_db: f32,
        /// QA gate: minimum required held-out timbre cosine similarity (`0.0..=1.0`).
        #[arg(long, default_value_t = 0.90)]
        min_cosine_sim: f32,
        /// Optional directory to save paired `[Original -> 0.5s pause -> Simulacrum]` A/B WAV renders.
        #[arg(long)]
        showcase_ab_dir: Option<PathBuf>,
        /// Max paired A/B showcase WAVs to save per crawl run when `--showcase-ab-dir` is set.
        #[arg(long, default_value_t = 5)]
        showcase_max: usize,
        /// Recompile all discovered presets ignoring existing deduplication ledger entries.
        #[arg(long, default_value_t = false)]
        force: bool,
        /// Keep patches that fail the QA gate (marked `shuffleEligible: false` in manifest).
        #[arg(long, default_value_t = false)]
        keep_rejected: bool,
    },

    /// Deterministically merge multiple staged crawl directories into a single unified Simulacrum library,
    /// enforcing two-tier deduplication (`source_sha256` + `afp1`) and same-name collision disambiguation.
    MergeLibraries {
        /// Comma-separated or repeated staged library directories containing `preset-manifest.json`.
        #[arg(long, value_delimiter = ',', required = true)]
        inputs: Vec<PathBuf>,
        /// Destination unified library directory.
        #[arg(long)]
        out_library: PathBuf,
        /// Start destination library clean instead of appending to existing `out_library`.
        #[arg(long, default_value_t = false)]
        clean_out: bool,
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
    pub sands_category: String,
    pub desktop_categories: Vec<String>,
    pub sands_role: String,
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
    pub distortion_index: f32,
    pub stereo_width: f32,
    pub sustain_centroid_hz: f32,
    pub lfo_rate_hz: f32,
    pub lfo_vibrato_cents: f32,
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
            synth,
            category,
            oracle_lib,
            vst3,
            vst3_daemon_bin,
            preset,
            oracle_cmd,
            out_patch,
            out_renders,
            generations,
        } => {
            let mut raw_preset_bytes = Vec::new();
            let mut folder_hint = String::new();
            let mut resolved_preset_file: Option<PathBuf> = None;
            if let Some(ref p) = preset {
                let p_str = p.to_string_lossy();
                let actual_file = if let Some((_, rhs)) = p_str.split_once("::") {
                    PathBuf::from(rhs)
                } else {
                    p.clone()
                };
                folder_hint = actual_file
                    .parent()
                    .map(|par| par.to_string_lossy().into_owned())
                    .unwrap_or_default();
                if actual_file.is_file() {
                    raw_preset_bytes = std::fs::read(&actual_file).map_err(|e| {
                        format!("Failed reading preset {}: {e}", actual_file.display())
                    })?;
                    resolved_preset_file = Some(actual_file);
                }
            }

            let oracle: Box<dyn TargetOracle> = if let Some(vst3_bundle) = vst3 {
                let pool = Arc::new(Vst3DaemonPool::new(vst3_daemon_bin, vst3_bundle)?);
                if let Some(ref preset_path) = resolved_preset_file {
                    let unwrapped = unwrap_preset_for_vst3(preset_path, &raw_preset_bytes)?;
                    pool.load_state(&unwrapped)?;
                }
                Box::new(BoundVst3Oracle {
                    label: name.clone(),
                    pool,
                })
            } else if let Some(lib_path) = oracle_lib {
                Box::new(WebAbiSharedLibOracle::load(
                    &name,
                    &lib_path,
                    raw_preset_bytes.clone(),
                    None,
                )?)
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
                return Err("Specify --vst3 <Plugin.vst3>, --oracle-lib <dylib/so>, or --oracle-cmd <host_bridge>".to_string());
            };

            println!("==> Probing target patch '{}'...", oracle.name());
            let session = run_active_probes(oracle.as_ref(), sample_rate)?;
            println!(
                "    Detected mode={:?}, glide={:.1}ms, harmonicity={:.2}, odd/even={:.2}, accent={:.2}, dist={:.2}, width={:.2}",
                session.forensics.detected_voice_mode,
                session.forensics.estimated_glide_ms,
                session.forensics.harmonicity_ratio,
                session.forensics.odd_even_ratio,
                session.forensics.accent_jump_score,
                session.forensics.distortion_index,
                session.forensics.stereo_width
            );

            let sands_cat =
                classify_sands_category(&category, &folder_hint, &name, &session.forensics);

            let cfg = CompilerConfig {
                generations,
                population: 16,
                polish_steps: 2,
            };
            println!(
                "==> Inverse-compiling Simulacrum PatchSpec (S&S Category: {}, Role: {})...",
                sands_cat.as_str(),
                sands_cat.instrument_role()
            );
            let (mut patch, report) =
                compile_patch_from_probes(&name, sands_cat.as_str(), &session, cfg);
            let prov = attach_sands_provenance(
                &mut patch,
                &synth,
                &category,
                &folder_hint,
                &name,
                &raw_preset_bytes,
                &session,
            );

            if let Some(parent) = out_patch.parent() {
                std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
            }
            let json = serde_json::to_string_pretty(&patch).map_err(|e| e.to_string())?;
            std::fs::write(&out_patch, &json).map_err(|e| e.to_string())?;
            println!(
                "==> Wrote {} ({} bytes, topology={}, S&S buckets={:?}, source_sha256={}.., train ERB={:.2} dB, STFT={:.2} dB in {:.1}s)",
                out_patch.display(),
                json.len(),
                report.chosen_topology,
                prov.desktop_categories,
                &prov.source_sha256[..12],
                report.final_train_metrics.erb_envelope_db,
                report.final_train_metrics.multi_res_stft_db,
                report.compile_seconds
            );

            if let Some(render_dir) = out_renders {
                let seq = pick_validation_sequence(sands_cat, &session.forensics, sample_rate);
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

        Commands::Render { patch, out, phrase } => {
            let json_text = std::fs::read_to_string(&patch)
                .map_err(|e| format!("Failed reading {}: {e}", patch.display()))?;
            let spec: PatchSpec = serde_json::from_str(&json_text)
                .map_err(|e| format!("Invalid PatchSpec JSON in {}: {e}", patch.display()))?;
            let seq = match phrase.to_ascii_lowercase().as_str() {
                "bass" | "acid" => acid_bassline_sequence(sample_rate),
                "chords" | "pad" | "pads" | "poly" => poly_chord_progression(sample_rate),
                "keys" | "lead" | "arp" | "ep" => expressive_keys_phrase(sample_rate),
                _ => {
                    let cat_lower = spec.category.to_ascii_lowercase();
                    if format!("{:?}", spec.voice_mode).contains("Mono")
                        || cat_lower.contains("bass")
                    {
                        acid_bassline_sequence(sample_rate)
                    } else if cat_lower.contains("pad")
                        || cat_lower.contains("string")
                        || cat_lower.contains("choir")
                        || cat_lower.contains("brass")
                    {
                        poly_chord_progression(sample_rate)
                    } else {
                        expressive_keys_phrase(sample_rate)
                    }
                }
            };
            let title = spec.name.clone();
            let category = spec.category.clone();
            let oracle = SimulacrumNativeOracle::new(spec);
            let rendered = oracle.render(sample_rate, seq.total_frames, &seq.events)?;
            if let Some(parent) = out.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
            }
            rendered.write_wav(&out)?;
            println!(
                "==> Rendered '{}' (category: {}, sequence: {}) -> {}",
                title,
                category,
                seq.id,
                out.display()
            );
            Ok(())
        }

        Commands::Crawl {
            synth,
            bank_dir,
            out_library,
            oracle_lib,
            vst3,
            vst3_daemon_bin,
            oracle_cmd,
            plugin,
            extensions,
            limit,
            shard_index,
            shard_count,
            generations,
            max_erb_db,
            min_cosine_sim,
            showcase_ab_dir,
            showcase_max,
            force,
            keep_rejected,
        } => {
            if shard_count == 0 || shard_index >= shard_count {
                return Err(format!(
                    "Invalid shard config: shard_index ({shard_index}) must be < shard_count ({shard_count})"
                ));
            }
            if oracle_lib.is_none() && vst3.is_none() && oracle_cmd.is_none() {
                return Err(
                    "Specify --vst3 <Plugin.vst3>, --oracle-lib <dylib/so>, or --oracle-cmd <host_bridge>"
                        .to_string(),
                );
            }
            let vst3_pool = if let Some(ref vst3_bundle) = vst3 {
                Some(Arc::new(Vst3DaemonPool::new(
                    vst3_daemon_bin,
                    vst3_bundle.clone(),
                )?))
            } else {
                None
            };

            let allowed_exts: Vec<String> = extensions
                .split(',')
                .map(|s| s.trim().trim_start_matches('.').to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect();

            let opts = CrawlOptions {
                synth_name: synth.clone(),
                sample_rate,
                generations,
                limit,
                shard_index,
                shard_count,
                force_recompile: force,
                keep_rejected,
                qa_gate: QaGateConfig {
                    max_erb_db,
                    min_cosine_sim,
                    ..Default::default()
                },
                showcase_ab_dir,
                showcase_max,
            };

            println!(
                "==> Starting Simulacrum Batch Foundry Crawl for '{}' from {}",
                synth,
                bank_dir.display()
            );
            let summary = crawl_preset_bank(
                &bank_dir,
                &out_library,
                &allowed_exts,
                &opts,
                |meta, raw_bytes| {
                    if let Some(ref pool) = vst3_pool {
                        let unwrapped = unwrap_preset_for_vst3(&meta.path, raw_bytes)?;
                        pool.load_state(&unwrapped)?;
                        Ok(Box::new(BoundVst3Oracle {
                            label: meta.display_name.clone(),
                            pool: Arc::clone(pool),
                        }))
                    } else if let Some(ref lib_path) = oracle_lib {
                        Ok(Box::new(WebAbiSharedLibOracle::load(
                            &meta.display_name,
                            lib_path,
                            raw_bytes.to_vec(),
                            None,
                        )?))
                    } else if let Some(ref cmd_path) = oracle_cmd {
                        let spec_arg = if let Some(ref plug_path) = plugin {
                            format!("{}::{}", plug_path.display(), meta.path.display())
                        } else {
                            meta.path.to_string_lossy().into_owned()
                        };
                        Ok(Box::new(CommandPluginOracle {
                            label: meta.display_name.clone(),
                            program: cmd_path.clone(),
                            extra_args: vec![spec_arg],
                        }))
                    } else {
                        Err("No oracle configured".to_string())
                    }
                },
            )?;

            println!(
                "\n==> Batch Crawl Complete for '{}' ({} files scanned):",
                summary.synth_name, summary.discovered_files
            );
            println!(
                "    Accepted: {} (auto-retried: {}, disambiguated names: {})",
                summary.compiled_accepted,
                summary.retried_and_accepted,
                summary.disambiguated_same_name
            );
            println!(
                "    Skipped Duplicates: {} exact source_sha256 (pre-probe) + {} acoustic fingerprint (post-probe)",
                summary.skipped_exact_source_sha, summary.skipped_acoustic_duplicate
            );
            println!(
                "    Rejected QA: {} | Failed Load/Probe: {} | Total Catalog Presets: {}",
                summary.rejected_qa_gate,
                summary.failed_load_or_probe,
                summary.total_catalog_presets
            );
            println!(
                "    Manifests: {}/preset-manifest.json & {}/desktop-category-manifest.json",
                out_library.display(),
                out_library.display()
            );
            Ok(())
        }

        Commands::MergeLibraries {
            inputs,
            out_library,
            clean_out,
        } => {
            let rep = merge_staged_libraries(&inputs, &out_library, clean_out)?;
            println!(
                "==> Merged {} staged libraries ({} entries examined) -> {} unified presets in {}",
                rep.inputs_scanned,
                rep.entries_examined,
                rep.total_unified_presets,
                out_library.display()
            );
            println!(
                "    Imported: {} | Skipped exact SHA-256: {} | Skipped acoustic dup: {} | Disambiguated names: {}",
                rep.imported_into_unified,
                rep.skipped_exact_source_sha,
                rep.skipped_acoustic_duplicate,
                rep.disambiguated_same_name
            );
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

struct TargetSpec<'a> {
    id: &'a str,
    simulacrum_name: &'a str,
    raw_category: &'a str,
    synth_name: &'a str,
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
    let sim_abi_lib = sim_abi_candidates.iter().find(|p| p.exists()).cloned();

    let targets: &[TargetSpec] = &[
        // --- Family 1: Open303 (TB-303 Diode-Ladder Acid Engine) ---
        TargetSpec {
            id: "01_acid_saw_1987",
            simulacrum_name: "Silver Acid Saw",
            raw_category: "Acid",
            synth_name: "Open303",
            engine_label: "Open303 (C++ Diode-Ladder Acid)",
            lib_stem: "libopen303_oracle",
            preset_rel_path: "presets/open303/acid-classic/phuture-1987-saw.json",
        },
        TargetSpec {
            id: "02_acid_hollow_square",
            simulacrum_name: "Hollow Box Pulse",
            raw_category: "Acid",
            synth_name: "Open303",
            engine_label: "Open303 (C++ Diode-Ladder Acid)",
            lib_stem: "libopen303_oracle",
            preset_rel_path: "presets/open303/acid-classic/silver-box-hollow-square.json",
        },
        TargetSpec {
            id: "03_acid_overdrive_screamer",
            simulacrum_name: "Overdriven Warehouse Acid",
            raw_category: "Acid",
            synth_name: "Open303",
            engine_label: "Open303 (C++ Diode-Ladder Acid)",
            lib_stem: "libopen303_oracle",
            preset_rel_path: "presets/open303/overdriven-acid/rave-distortion-screamer.json",
        },
        // --- Family 2: MSFA (6-Operator Digital FM Engine) ---
        TargetSpec {
            id: "04_fm_crystal_tines_ep",
            simulacrum_name: "Luminous FM Tines",
            raw_category: "E. Pianos",
            synth_name: "MSFA DX7",
            engine_label: "MSFA (C++ 6-Op FM)",
            lib_stem: "libmsfa_oracle",
            preset_rel_path: "presets/msfa/patches_factory/E. Pianos/Crystal Tines.dx7",
        },
        TargetSpec {
            id: "05_fm_tubular_chime",
            simulacrum_name: "Astral Chime Bell",
            raw_category: "Bells & Mallets",
            synth_name: "MSFA DX7",
            engine_label: "MSFA (C++ 6-Op FM)",
            lib_stem: "libmsfa_oracle",
            preset_rel_path: "presets/msfa/patches_factory/Bells & Mallets/Tubular Chime.dx7",
        },
        TargetSpec {
            id: "06_fm_slap_bass",
            simulacrum_name: "Iron Snap FM Bass",
            raw_category: "FM Basses",
            synth_name: "MSFA DX7",
            engine_label: "MSFA (C++ 6-Op FM)",
            lib_stem: "libmsfa_oracle",
            preset_rel_path: "presets/msfa/patches_factory/FM Basses/Slap Snap Bass.dx7",
        },
        // --- Family 3: OB-Xf (Polyphonic Virtual-Analog Subtractive Engine) ---
        TargetSpec {
            id: "07_obxf_analog_brass",
            simulacrum_name: "Gilded Poly Brass",
            raw_category: "Brass",
            synth_name: "OB-Xf",
            engine_label: "OB-Xf (C++ Poly Analog)",
            lib_stem: "libobxf_oracle",
            preset_rel_path: "presets/obxf/J60 Brass.fxp",
        },
        TargetSpec {
            id: "08_obxf_synthy_ensemble",
            simulacrum_name: "Velvet Analog Ensemble",
            raw_category: "Pad",
            synth_name: "OB-Xf",
            engine_label: "OB-Xf (C++ Poly Analog)",
            lib_stem: "libobxf_oracle",
            preset_rel_path: "presets/obxf/Gentle Synthy Ensemble.fxp",
        },
        TargetSpec {
            id: "09_obxf_analog_marimba",
            simulacrum_name: "Resonant Wood Marimba",
            raw_category: "",
            synth_name: "OB-Xf",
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
    println!(" SIMULACRUM PATCH FOUNDRY — CROSS-SYNTH BLIND PROBE & HELD-OUT SEQUENCE BENCHMARK");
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
            WebAbiSharedLibOracle::load(t.id, &lib_path, preset_bytes.clone(), None)?;

        println!(
            "\n--> [{}] Target: {} :: {}",
            t.id, t.engine_label, t.preset_rel_path
        );
        let session = run_active_probes(&target_oracle, sr)?;
        println!(
            "    Forensics: mode={:?}, glide={:.1}ms, harm={:.2}, odd/even={:.2}, accent={:.2}, dist={:.2}, centroid={:.0}Hz, width={:.2}, lfo={:.1}Hz/{:.1}c",
            session.forensics.detected_voice_mode,
            session.forensics.estimated_glide_ms,
            session.forensics.harmonicity_ratio,
            session.forensics.odd_even_ratio,
            session.forensics.accent_jump_score,
            session.forensics.distortion_index,
            session.forensics.sustain_centroid_hz,
            session.forensics.stereo_width,
            session.forensics.extracted_lfo.rate_hz,
            session.forensics.extracted_lfo.pitch_vibrato_cents
        );

        let sands_cat = classify_sands_category(
            t.raw_category,
            t.preset_rel_path,
            t.simulacrum_name,
            &session.forensics,
        );

        let (mut compiled_patch, comp_rep): (_, CompilationReport) =
            compile_patch_from_probes(t.simulacrum_name, sands_cat.as_str(), &session, cfg);

        let prov = attach_sands_provenance(
            &mut compiled_patch,
            t.synth_name,
            t.raw_category,
            t.preset_rel_path,
            t.simulacrum_name,
            &preset_bytes,
            &session,
        );

        let patch_json = serde_json::to_vec_pretty(&compiled_patch).map_err(|e| e.to_string())?;
        let patch_file = patches_dir.join(format!("{}.json", t.id));
        std::fs::write(&patch_file, &patch_json).map_err(|e| e.to_string())?;

        // Evaluate strictly on a HELD-OUT musical MIDI sequence!
        let seq = pick_validation_sequence(sands_cat, &session.forensics, sr);
        let target_seq_audio = target_oracle.render(sr, seq.total_frames, &seq.events)?;
        let target_seq_prep = analyzer.prepare_target(&target_seq_audio);

        // Baseline: loudness-matched default Init-Saw patch
        let mut init_patch = SimulacrumEngine::default_patch();
        let init_probe = SimulacrumNativeOracle::new(init_patch.clone()).render(
            sr,
            seq.total_frames,
            &seq.events,
        )?;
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
            SimulacrumNativeOracle::new(compiled_patch.clone()).render(
                sr,
                seq.total_frames,
                &seq.events,
            )?
        };
        let clone_metrics = analyzer.compare(&target_seq_prep, &clone_audio);

        target_seq_audio.write_wav(
            &report_dir
                .join("audio")
                .join(format!("{}_target.wav", t.id)),
        )?;
        clone_audio.write_wav(
            &report_dir
                .join("audio")
                .join(format!("{}_simulacrum.wav", t.id)),
        )?;

        let stft_imp = init_metrics.multi_res_stft_db - clone_metrics.multi_res_stft_db;
        let erb_imp = init_metrics.erb_envelope_db - clone_metrics.erb_envelope_db;

        println!(
            "    S&S Category: {} (role={}, Desktop buckets={:?}) | Topology: {} ({:.1}s, {} B JSON)",
            prov.sands_category.as_str(),
            prov.role,
            prov.desktop_categories,
            comp_rep.chosen_topology,
            comp_rep.compile_seconds,
            patch_json.len()
        );
        if !comp_rep.residual_mutations_applied.is_empty() {
            println!("    Mutations: {:?}", comp_rep.residual_mutations_applied);
        }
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
            sands_category: prov.sands_category.as_str().to_string(),
            desktop_categories: prov.desktop_categories,
            sands_role: prov.role,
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
                distortion_index: session.forensics.distortion_index,
                stereo_width: session.forensics.stereo_width,
                sustain_centroid_hz: session.forensics.sustain_centroid_hz,
                lfo_rate_hz: session.forensics.extracted_lfo.rate_hz,
                lfo_vibrato_cents: session.forensics.extracted_lfo.pitch_vibrato_cents,
            },
        });
    }

    let report_json = serde_json::to_string_pretty(&entries).map_err(|e| e.to_string())?;
    std::fs::write(report_dir.join("benchmark_report.json"), &report_json)
        .map_err(|e| e.to_string())?;

    let md = format_markdown_report(&entries);
    std::fs::write(report_dir.join("VALIDATION_REPORT.md"), &md).map_err(|e| e.to_string())?;

    println!(
        "\n==> Saved full benchmark report to {}/VALIDATION_REPORT.md",
        report_dir.display()
    );
    Ok(())
}

fn format_markdown_report(entries: &[BenchmarkEntryReport]) -> String {
    let mut out = String::new();
    out.push_str("# Simulacrum Cross-Synth Validation Report\n\n");
    out.push_str("Evaluated strictly on **held-out multi-bar musical MIDI sequences** (never seen during active probing or optimization) through the `WEB_INSTRUMENT_ABI_V1` (`0x46574901`) binary interface.\n\n");
    out.push_str("| Patch ID | Source Synth Engine | S&S Category & Buckets | Synthesized Topology | Voice Mode | Held-Out Sequence | Init MR-STFT (dB) | Simulacrum MR-STFT (dB) | ERB Env (dB) | Timbre Cosine | Env Corr | Patch Size |\n");
    out.push_str(
        "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );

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
            "| `{}` | {} | `{}` (`{}`) | `{}` | `{}` | `{}` | {:.2} | **{:.2}** | **{:.2}** | **{:.3}** | **{:.3}** | {:.1} KB |\n",
            e.id,
            e.source_engine,
            e.sands_category,
            e.desktop_categories.join(", "),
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
        "| **AVERAGE** | *3 C++ Synth Families* | *24/44 S&S Taxonomy* | *Inverse-Compiled* | *Auto* | *Held-Out MIDI* | {:.2} | **{:.2}** | **{:.2}** | **{:.3}** | **{:.3}** | — |\n",
        sum_init_stft / n,
        sum_sim_stft / n,
        sum_sim_erb / n,
        sum_cos / n,
        sum_env / n,
    ));
    out
}
