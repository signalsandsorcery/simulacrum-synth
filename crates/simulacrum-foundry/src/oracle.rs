//! Cross-platform `TargetOracle` abstraction for driving external C++ headless synths,
//! `WEB_INSTRUMENT_ABI_V1` shared libraries (`.so`/`.dylib`), macOS VST3/AU command bridges (`Summoner` / `pedalboard`),
//! and native `SimulacrumEngine` instances with frame-accurate MIDI sequences.

use std::ffi::{c_char, c_void, CStr};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use libloading::Library;
use serde::{Deserialize, Serialize};
use simulacrum_core::{PatchSpec, SimulacrumEngine};

/// Frame-accurate 3-byte MIDI event.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MidiEvent {
    pub frame: usize,
    pub status: u8,
    pub data1: u8,
    pub data2: u8,
}

impl MidiEvent {
    pub const fn note_on(frame: usize, note: u8, vel: u8) -> Self {
        Self {
            frame,
            status: 0x90,
            data1: note,
            data2: vel,
        }
    }

    pub const fn note_off(frame: usize, note: u8) -> Self {
        Self {
            frame,
            status: 0x80,
            data1: note,
            data2: 0,
        }
    }

    pub const fn cc(frame: usize, controller: u8, value: u8) -> Self {
        Self {
            frame,
            status: 0xB0,
            data1: controller,
            data2: value,
        }
    }
}

/// Rendered stereo PCM buffer.
#[derive(Debug, Clone)]
pub struct StereoBuffer {
    pub sample_rate: f32,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

impl StereoBuffer {
    pub fn zeros(sample_rate: f32, frames: usize) -> Self {
        Self {
            sample_rate,
            left: vec![0.0; frames],
            right: vec![0.0; frames],
        }
    }

    pub fn len(&self) -> usize {
        self.left.len().min(self.right.len())
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn mono(&self) -> Vec<f32> {
        self.left
            .iter()
            .zip(&self.right)
            .map(|(l, r)| 0.5 * (l + r))
            .collect()
    }

    pub fn rms(&self) -> f32 {
        let n = self.len();
        if n == 0 {
            return 0.0;
        }
        let sum: f32 = self
            .left
            .iter()
            .zip(&self.right)
            .map(|(l, r)| 0.5 * (l * l + r * r))
            .sum();
        (sum / n as f32).sqrt()
    }

    pub fn peak(&self) -> f32 {
        self.left
            .iter()
            .chain(&self.right)
            .fold(0.0f32, |acc, &x| acc.max(x.abs()))
    }

    /// Ratio of stereo Side RMS (`(L-R)/2`) to Mid RMS (`(L+R)/2`). `0.0` = pure mono, `>0.1` = wide stereo.
    pub fn stereo_side_mid_ratio(&self) -> f32 {
        let mut mid_e = 0.0f32;
        let mut side_e = 0.0f32;
        for (&l, &r) in self.left.iter().zip(&self.right) {
            let m = 0.5 * (l + r);
            let s = 0.5 * (l - r);
            mid_e += m * m;
            side_e += s * s;
        }
        if mid_e < 1e-10 {
            0.0
        } else {
            (side_e / mid_e).sqrt()
        }
    }

    pub fn write_wav(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: self.sample_rate.round() as u32,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut writer = hound::WavWriter::create(path, spec).map_err(|e| e.to_string())?;
        for (&l, &r) in self.left.iter().zip(&self.right) {
            let sl = (l.clamp(-1.0, 1.0) * 32767.0) as i16;
            let sr = (r.clamp(-1.0, 1.0) * 32767.0) as i16;
            writer.write_sample(sl).map_err(|e| e.to_string())?;
            writer.write_sample(sr).map_err(|e| e.to_string())?;
        }
        writer.finalize().map_err(|e| e.to_string())
    }

    pub fn read_wav(path: &Path) -> Result<Self, String> {
        let mut reader = hound::WavReader::open(path).map_err(|e| e.to_string())?;
        let spec = reader.spec();
        let sr = spec.sample_rate as f32;
        let ch = spec.channels.max(1) as usize;
        let samples: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => {
                reader.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect()
            }
            hound::SampleFormat::Int => {
                let scale =
                    1.0 / ((1i64 << (spec.bits_per_sample.saturating_sub(1))) as f32).max(1.0);
                reader
                    .samples::<i32>()
                    .map(|s| s.unwrap_or(0) as f32 * scale)
                    .collect()
            }
        };
        let frames = samples.len() / ch;
        let mut left = Vec::with_capacity(frames);
        let mut right = Vec::with_capacity(frames);
        for i in 0..frames {
            let l = samples[i * ch];
            let r = if ch > 1 { samples[i * ch + 1] } else { l };
            left.push(l);
            right.push(r);
        }
        Ok(Self {
            sample_rate: sr,
            left,
            right,
        })
    }
}

/// Trait implemented by any target synthesizer patch we want to probe, clone, or benchmark.
pub trait TargetOracle: Send + Sync {
    fn name(&self) -> &str;
    fn render(
        &self,
        sample_rate: f32,
        total_frames: usize,
        events: &[MidiEvent],
    ) -> Result<StereoBuffer, String>;

    /// Renders at an explicit host transport tempo in BPM (used to detect tempo-synced LFOs/delays).
    /// Oracles without host transport tempo fall back to `render`.
    fn render_with_bpm(
        &self,
        sample_rate: f32,
        total_frames: usize,
        bpm: f32,
        events: &[MidiEvent],
    ) -> Result<StereoBuffer, String> {
        let _ = bpm;
        self.render(sample_rate, total_frames, events)
    }

    /// True when `render_with_bpm` forwards host BPM to the target instrument.
    fn supports_host_tempo(&self) -> bool {
        false
    }
}

/// Direct zero-FFI in-process oracle for `SimulacrumEngine` + `PatchSpec`.
pub struct SimulacrumNativeOracle {
    pub patch: PatchSpec,
}

impl SimulacrumNativeOracle {
    pub fn new(patch: PatchSpec) -> Self {
        Self { patch }
    }
}

impl TargetOracle for SimulacrumNativeOracle {
    fn name(&self) -> &str {
        &self.patch.name
    }

    fn render(
        &self,
        sample_rate: f32,
        total_frames: usize,
        events: &[MidiEvent],
    ) -> Result<StereoBuffer, String> {
        let mut engine = SimulacrumEngine::new(sample_rate);
        engine.load_patch(self.patch.clone());

        let mut sorted = events.to_vec();
        sorted.sort_by_key(|e| e.frame);

        let block = 32usize;
        let mut out = StereoBuffer::zeros(sample_rate, total_frames);
        let mut ev_idx = 0usize;
        let mut cursor = 0usize;

        while cursor < total_frames {
            let end = (cursor + block).min(total_frames);
            while ev_idx < sorted.len() && sorted[ev_idx].frame < end {
                let e = sorted[ev_idx];
                engine.midi_event(e.status, e.data1, e.data2);
                ev_idx += 1;
            }
            engine.process_block(&mut out.left[cursor..end], &mut out.right[cursor..end]);
            cursor = end;
        }
        Ok(out)
    }
}

type FnGetBlockSize = unsafe extern "C" fn() -> i32;
type FnCreate = unsafe extern "C" fn(f32) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnSetPolyphony = unsafe extern "C" fn(*mut c_void, i32);
type FnLoadPreset = unsafe extern "C" fn(*mut c_void, *const u8, i32) -> u8;
// Using zero-extended u32 arguments is ABI-identical for both (uint8_t, uint8_t, uint8_t)
// and (int32_t, int32_t, int32_t) callees on x86_64 System V and aarch64 AAPCS64.
type FnMidiEvent = unsafe extern "C" fn(*mut c_void, u32, u32, u32);
type FnProcess = unsafe extern "C" fn(*mut c_void, *mut f32, *mut f32);
type FnLastError = unsafe extern "C" fn() -> *const c_char;

struct AbiVtable {
    _lib: Library,
    get_block_size: FnGetBlockSize,
    create: FnCreate,
    destroy: FnDestroy,
    set_polyphony: FnSetPolyphony,
    load_preset: FnLoadPreset,
    midi_event: FnMidiEvent,
    process_32: FnProcess,
    last_error: FnLastError,
}

unsafe impl Send for AbiVtable {}

/// Dynamic loader for any native `.so` / `.dylib` exporting Signals & Sorcery `WEB_INSTRUMENT_ABI_V1`
/// (`MSFA` 6-op FM, `Open303` TB-303 Acid, `OB-Xf` Analog Poly, `Surge-headless`, or `libsimulacrum_abi`).
pub struct WebAbiSharedLibOracle {
    label: String,
    preset_bytes: Vec<u8>,
    program_change: Option<u8>,
    vtable: Mutex<AbiVtable>,
}

impl WebAbiSharedLibOracle {
    pub fn load(
        label: impl Into<String>,
        lib_path: &Path,
        preset_bytes: Vec<u8>,
        program_change: Option<u8>,
    ) -> Result<Self, String> {
        unsafe {
            let lib = Library::new(lib_path)
                .map_err(|e| format!("Failed to load {}: {e}", lib_path.display()))?;
            let get_block_size = *lib
                .get::<FnGetBlockSize>(b"wasm_synth_get_block_size\0")
                .map_err(|e| e.to_string())?;
            let create = *lib
                .get::<FnCreate>(b"wasm_synth_create\0")
                .map_err(|e| e.to_string())?;
            let destroy = *lib
                .get::<FnDestroy>(b"wasm_synth_destroy\0")
                .map_err(|e| e.to_string())?;
            let set_polyphony = *lib
                .get::<FnSetPolyphony>(b"wasm_synth_set_polyphony\0")
                .map_err(|e| e.to_string())?;
            let load_preset = *lib
                .get::<FnLoadPreset>(b"wasm_synth_load_preset\0")
                .map_err(|e| e.to_string())?;
            let midi_event = *lib
                .get::<FnMidiEvent>(b"wasm_synth_midi_event\0")
                .map_err(|e| e.to_string())?;
            let process_32 = *lib
                .get::<FnProcess>(b"wasm_synth_process_32\0")
                .map_err(|e| e.to_string())?;
            let last_error = *lib
                .get::<FnLastError>(b"wasm_synth_last_error\0")
                .map_err(|e| e.to_string())?;

            Ok(Self {
                label: label.into(),
                preset_bytes,
                program_change,
                vtable: Mutex::new(AbiVtable {
                    _lib: lib,
                    get_block_size,
                    create,
                    destroy,
                    set_polyphony,
                    load_preset,
                    midi_event,
                    process_32,
                    last_error,
                }),
            })
        }
    }
}

impl TargetOracle for WebAbiSharedLibOracle {
    fn name(&self) -> &str {
        &self.label
    }

    fn render(
        &self,
        sample_rate: f32,
        total_frames: usize,
        events: &[MidiEvent],
    ) -> Result<StereoBuffer, String> {
        let guard = self
            .vtable
            .lock()
            .map_err(|_| "Mutex poisoned".to_string())?;
        unsafe {
            let block_size = (guard.get_block_size)().max(1) as usize;
            let handle = (guard.create)(sample_rate);
            if handle.is_null() {
                return Err(format!("wasm_synth_create failed for {}", self.label));
            }
            (guard.set_polyphony)(handle, 16);

            if !self.preset_bytes.is_empty() {
                let ok = (guard.load_preset)(
                    handle,
                    self.preset_bytes.as_ptr(),
                    self.preset_bytes.len() as i32,
                );
                if ok == 0 {
                    let err_ptr = (guard.last_error)();
                    let msg = if err_ptr.is_null() {
                        "unknown error".to_string()
                    } else {
                        CStr::from_ptr(err_ptr).to_string_lossy().into_owned()
                    };
                    (guard.destroy)(handle);
                    return Err(format!(
                        "wasm_synth_load_preset failed on {}: {msg}",
                        self.label
                    ));
                }
            }

            if let Some(pc) = self.program_change {
                (guard.midi_event)(handle, 0xC0, pc as u32, 0);
            }

            let mut sorted = events.to_vec();
            sorted.sort_by_key(|e| e.frame);

            let mut out = StereoBuffer::zeros(sample_rate, total_frames);
            let mut tmp_l = vec![0.0f32; block_size];
            let mut tmp_r = vec![0.0f32; block_size];
            let mut ev_idx = 0usize;
            let mut cursor = 0usize;

            while cursor < total_frames {
                let end = (cursor + block_size).min(total_frames);
                while ev_idx < sorted.len() && sorted[ev_idx].frame < cursor + block_size {
                    let e = sorted[ev_idx];
                    (guard.midi_event)(handle, e.status as u32, e.data1 as u32, e.data2 as u32);
                    ev_idx += 1;
                }
                tmp_l.fill(0.0);
                tmp_r.fill(0.0);
                (guard.process_32)(handle, tmp_l.as_mut_ptr(), tmp_r.as_mut_ptr());
                let copy_n = end - cursor;
                out.left[cursor..end].copy_from_slice(&tmp_l[..copy_n]);
                out.right[cursor..end].copy_from_slice(&tmp_r[..copy_n]);
                cursor += block_size;
            }

            (guard.destroy)(handle);
            Ok(out)
        }
    }
}

/// External CLI command bridge for macOS commercial VST3 / AudioUnit hosts (e.g. `Summoner` or `pedalboard`).
/// Invokes `<command> <events_json_path> <output_wav_path> <sample_rate> <total_frames>`.
pub struct CommandPluginOracle {
    pub label: String,
    pub program: PathBuf,
    pub extra_args: Vec<String>,
}

impl TargetOracle for CommandPluginOracle {
    fn name(&self) -> &str {
        &self.label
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
        let tmp_dir = std::env::temp_dir();
        let pid = std::process::id();
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let ev_path = tmp_dir.join(format!("simulacrum_ev_{pid}_{stamp}.json"));
        let wav_path = tmp_dir.join(format!("simulacrum_out_{pid}_{stamp}.wav"));

        let json = serde_json::to_vec(events).map_err(|e| e.to_string())?;
        std::fs::write(&ev_path, json).map_err(|e| e.to_string())?;

        let status = Command::new(&self.program)
            .env("SIMULACRUM_PROBE_BPM", format!("{bpm:.2}"))
            .args(&self.extra_args)
            .arg(&ev_path)
            .arg(&wav_path)
            .arg(format!("{}", sample_rate.round() as u32))
            .arg(format!("{total_frames}"))
            .status()
            .map_err(|e| {
                format!(
                    "Failed running external plugin host {}: {e}",
                    self.program.display()
                )
            })?;

        let _ = std::fs::remove_file(&ev_path);
        if !status.success() {
            let _ = std::fs::remove_file(&wav_path);
            return Err(format!("External plugin host exited with {status}"));
        }
        let buf = StereoBuffer::read_wav(&wav_path)?;
        let _ = std::fs::remove_file(&wav_path);
        Ok(buf)
    }
}
