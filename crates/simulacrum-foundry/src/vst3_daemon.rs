//! Persistent Crash-Isolated Native VST3 Oracle Host & Universal Vendor Preset Unwrapper.
//!
//! Converts commercial desktop preset formats directly into raw VST3 `IComponent::setState` streams:
//! - `.fxp` (`CcnK` / `FPCh` / `FBCh` — Xfer Serum, Surge XT, OB-Xf)
//! - `.h2p` (u-he Diva / Repro / Hive `#pgm=<name>\n` text script)
//! - `.vital` (Vital UTF-8 JSON wrapped in JUCE `VstW` + `CcnK`/`FBCh`/`Vita` container)
//! - `.nksf` (Native Instruments NKS RIFF container -> `PCHK[4..]` VST3 chunk)
//! - `.vstpreset` (Steinberg VST3 preset container -> `Comp` chunk)

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};

use crate::oracle::{MidiEvent, StereoBuffer, TargetOracle};

/// Converts an on-disk vendor preset file into the raw byte payload expected by `IComponent::setState`.
pub fn unwrap_preset_for_vst3(preset_path: &Path, raw_bytes: &[u8]) -> Result<Vec<u8>, String> {
    let ext = preset_path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();

    // 1. VST2 `.fxp` / `.fxb` (`CcnK`) — Serum (`XfsX`), Surge XT (`cjs3`), etc.
    if raw_bytes.len() > 60 && &raw_bytes[0..4] == b"CcnK" {
        let fx_magic = &raw_bytes[8..12];
        if fx_magic == b"FPCh" {
            let chunk_len =
                u32::from_be_bytes([raw_bytes[56], raw_bytes[57], raw_bytes[58], raw_bytes[59]])
                    as usize;
            let end = (60 + chunk_len).min(raw_bytes.len());
            return Ok(raw_bytes[60..end].to_vec());
        } else if fx_magic == b"FBCh" && raw_bytes.len() > 160 {
            let chunk_len = u32::from_be_bytes([
                raw_bytes[156],
                raw_bytes[157],
                raw_bytes[158],
                raw_bytes[159],
            ]) as usize;
            let end = (160 + chunk_len).min(raw_bytes.len());
            return Ok(raw_bytes[160..end].to_vec());
        }
    }

    // 2. u-he Diva `.h2p` plain-text script -> prepend `#pgm=<filename>\n`
    if ext == "h2p" {
        if raw_bytes.starts_with(b"#pgm=") {
            return Ok(raw_bytes.to_vec());
        }
        let fname = preset_path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| "preset.h2p".to_string());
        let header = format!("#pgm={fname}\n");
        let mut out = Vec::with_capacity(header.len() + raw_bytes.len());
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(raw_bytes);
        return Ok(out);
    }

    // 3. Vital `.vital` JSON -> wrap in JUCE `VstW` (16 bytes) + `CcnK`/`FBCh`/`Vita` (160 bytes)
    if ext == "vital" {
        if raw_bytes.starts_with(b"VstW") {
            return Ok(raw_bytes.to_vec());
        }
        let json_len = raw_bytes.len() as u32;
        let mut out = Vec::with_capacity(176 + raw_bytes.len());
        // VstW header: magic "VstW", header_size=8, version=1, flags=0 (all big-endian)
        out.extend_from_slice(b"VstW");
        out.extend_from_slice(&8u32.to_be_bytes());
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        // CcnK / FBCh bank chunk header (160 bytes)
        out.extend_from_slice(b"CcnK");
        out.extend_from_slice(&(152u32.saturating_add(json_len)).to_be_bytes());
        out.extend_from_slice(b"FBCh");
        out.extend_from_slice(&2u32.to_be_bytes()); // version = 2
        out.extend_from_slice(b"Vita"); // fxID
        out.extend_from_slice(&0x0001_0604u32.to_be_bytes()); // fxVersion
        out.extend_from_slice(&0u32.to_be_bytes()); // numPrograms
        out.extend_from_slice(&[0u8; 128]); // future[128]
        out.extend_from_slice(&json_len.to_be_bytes());
        out.extend_from_slice(raw_bytes);
        return Ok(out);
    }

    // 4. Native Instruments `.nksf` RIFF container -> extract `PCHK[4..]`
    if ext == "nksf" || (raw_bytes.len() > 16 && &raw_bytes[0..4] == b"RIFF" && &raw_bytes[8..12] == b"NIKS") {
        let mut pos = 12usize;
        while pos + 8 <= raw_bytes.len() {
            let cid = &raw_bytes[pos..pos + 4];
            let clen = u32::from_le_bytes([
                raw_bytes[pos + 4],
                raw_bytes[pos + 5],
                raw_bytes[pos + 6],
                raw_bytes[pos + 7],
            ]) as usize;
            let data_start = pos + 8;
            let data_end = (data_start + clen).min(raw_bytes.len());
            if cid == b"PCHK" && data_end > data_start + 4 {
                // Skip 4-byte NKS PCHK version `\x01\x00\x00\x00`
                return Ok(raw_bytes[data_start + 4..data_end].to_vec());
            }
            pos = data_start + clen + (clen & 1);
        }
        return Err(format!("No PCHK chunk found in NKSF file {}", preset_path.display()));
    }

    // 5. Steinberg `.vstpreset` (`VST3` 48-byte header) -> extract `Comp` chunk
    if raw_bytes.len() > 56 && &raw_bytes[0..4] == b"VST3" {
        let list_off = i64::from_le_bytes([
            raw_bytes[40],
            raw_bytes[41],
            raw_bytes[42],
            raw_bytes[43],
            raw_bytes[44],
            raw_bytes[45],
            raw_bytes[46],
            raw_bytes[47],
        ]) as usize;
        if list_off + 8 <= raw_bytes.len() && &raw_bytes[list_off..list_off + 4] == b"List" {
            let count = u32::from_le_bytes([
                raw_bytes[list_off + 4],
                raw_bytes[list_off + 5],
                raw_bytes[list_off + 6],
                raw_bytes[list_off + 7],
            ]) as usize;
            let mut cursor = list_off + 8;
            for _ in 0..count {
                if cursor + 20 > raw_bytes.len() {
                    break;
                }
                let id = &raw_bytes[cursor..cursor + 4];
                let off = i64::from_le_bytes(raw_bytes[cursor + 4..cursor + 12].try_into().unwrap())
                    as usize;
                let sz = i64::from_le_bytes(raw_bytes[cursor + 12..cursor + 20].try_into().unwrap())
                    as usize;
                if id == b"Comp" && off + sz <= raw_bytes.len() {
                    return Ok(raw_bytes[off..off + sz].to_vec());
                }
                cursor += 20;
            }
        }
    }

    Ok(raw_bytes.to_vec())
}

struct DaemonProc {
    child: Child,
    stdin: ChildStdin,
    stdout: ChildStdout,
    loads_since_spawn: usize,
}

impl Drop for DaemonProc {
    fn drop(&mut self) {
        let _ = self.stdin.write_all(&[9u8]);
        let _ = self.stdin.flush();
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Persistent out-of-process VST3 daemon host with automatic crash recovery.
pub struct Vst3DaemonPool {
    daemon_bin: PathBuf,
    vst3_path: PathBuf,
    proc: Mutex<Option<DaemonProc>>,
}

impl Vst3DaemonPool {
    pub fn new(daemon_bin: PathBuf, vst3_path: PathBuf) -> Result<Self, String> {
        if !daemon_bin.exists() {
            return Err(format!(
                "VST3 daemon binary missing at {} (run ./scripts/build-vst3-daemon.sh)",
                daemon_bin.display()
            ));
        }
        if !vst3_path.exists() {
            return Err(format!("VST3 plugin bundle not found: {}", vst3_path.display()));
        }
        let pool = Self {
            daemon_bin,
            vst3_path,
            proc: Mutex::new(None),
        };
        // Eagerly spawn once to verify plugin opens cleanly
        pool.ensure_started()?;
        Ok(pool)
    }

    fn spawn_child(&self) -> Result<DaemonProc, String> {
        let mut child = Command::new(&self.daemon_bin)
            .arg("--daemon")
            .arg(&self.vst3_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Failed spawning {}: {e}", self.daemon_bin.display()))?;
        let stdin = child.stdin.take().ok_or("Missing child stdin")?;
        let stdout = child.stdout.take().ok_or("Missing child stdout")?;
        Ok(DaemonProc {
            child,
            stdin,
            stdout,
            loads_since_spawn: 0,
        })
    }

    fn ensure_started(&self) -> Result<(), String> {
        let mut guard = self.proc.lock().map_err(|_| "Mutex poisoned".to_string())?;
        if guard.is_none() {
            *guard = Some(self.spawn_child()?);
        }
        Ok(())
    }

    /// Loads unwrapped VST3 component state into the persistent plugin instance (respawning if the previous preset crashed
    /// or periodically every 200 presets to prevent vendor plugin memory growth across 1,000+ preset banks).
    pub fn load_state(&self, state_bytes: &[u8]) -> Result<(), String> {
        for attempt in 0..2 {
            let mut guard = self.proc.lock().map_err(|_| "Mutex poisoned".to_string())?;
            if let Some(ref existing) = *guard {
                if existing.loads_since_spawn >= 200 {
                    *guard = None;
                }
            }
            if guard.is_none() {
                *guard = Some(self.spawn_child()?);
            }
            let res = (|| -> Result<(), String> {
                let p = guard.as_mut().unwrap();
                p.loads_since_spawn += 1;
                p.stdin
                    .write_all(&[1u8])
                    .map_err(|e| format!("Pipe write op1 failed: {e}"))?;
                p.stdin
                    .write_all(&(state_bytes.len() as u32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                p.stdin
                    .write_all(state_bytes)
                    .map_err(|e| e.to_string())?;
                p.stdin.flush().map_err(|e| e.to_string())?;

                let mut hdr = [0u8; 5];
                p.stdout
                    .read_exact(&mut hdr)
                    .map_err(|e| format!("Daemon crashed/EOF during setState: {e}"))?;
                let status = hdr[0];
                let msg_len = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
                let mut msg_buf = vec![0u8; msg_len];
                if msg_len > 0 {
                    p.stdout
                        .read_exact(&mut msg_buf)
                        .map_err(|e| e.to_string())?;
                }
                if status == 1 {
                    Ok(())
                } else {
                    Err(String::from_utf8_lossy(&msg_buf).into_owned())
                }
            })();

            match res {
                Ok(()) => return Ok(()),
                Err(e) => {
                    if e.contains("Pipe") || e.contains("crashed/EOF") {
                        *guard = None;
                        if attempt == 0 {
                            continue;
                        }
                    }
                    return Err(e);
                }
            }
        }
        Err("Failed loading VST3 state after respawn".to_string())
    }

    pub fn render_loaded(
        &self,
        sample_rate: f32,
        bpm: f32,
        total_frames: usize,
        events: &[MidiEvent],
    ) -> Result<StereoBuffer, String> {
        let mut guard = self.proc.lock().map_err(|_| "Mutex poisoned".to_string())?;
        if guard.is_none() {
            return Err("VST3 daemon lost loaded state before render".to_string());
        }
        let res = (|| -> Result<StereoBuffer, String> {
            let p = guard.as_mut().unwrap();
            p.stdin.write_all(&[2u8]).map_err(|e| e.to_string())?;
            p.stdin
                .write_all(&sample_rate.to_le_bytes())
                .map_err(|e| e.to_string())?;
            p.stdin
                .write_all(&bpm.to_le_bytes())
                .map_err(|e| e.to_string())?;
            p.stdin
                .write_all(&(total_frames as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;
            p.stdin
                .write_all(&(events.len() as u32).to_le_bytes())
                .map_err(|e| e.to_string())?;

            for ev in events {
                p.stdin
                    .write_all(&(ev.frame as u32).to_le_bytes())
                    .map_err(|e| e.to_string())?;
                p.stdin
                    .write_all(&[ev.status, ev.data1, ev.data2, 0u8])
                    .map_err(|e| e.to_string())?;
            }
            p.stdin.flush().map_err(|e| e.to_string())?;

            let mut hdr = [0u8; 5];
            p.stdout
                .read_exact(&mut hdr)
                .map_err(|e| format!("Daemon crashed/EOF during render: {e}"))?;
            let status = hdr[0];
            let len_field = u32::from_le_bytes([hdr[1], hdr[2], hdr[3], hdr[4]]) as usize;
            if status != 1 {
                let mut err_buf = vec![0u8; len_field];
                if len_field > 0 {
                    let _ = p.stdout.read_exact(&mut err_buf);
                }
                return Err(String::from_utf8_lossy(&err_buf).into_owned());
            }

            let byte_len = len_field * 4;
            let mut raw_l = vec![0u8; byte_len];
            let mut raw_r = vec![0u8; byte_len];
            p.stdout
                .read_exact(&mut raw_l)
                .map_err(|e| e.to_string())?;
            p.stdout
                .read_exact(&mut raw_r)
                .map_err(|e| e.to_string())?;

            let mut left = Vec::with_capacity(len_field);
            let mut right = Vec::with_capacity(len_field);
            for i in 0..len_field {
                let o = i * 4;
                left.push(f32::from_le_bytes([
                    raw_l[o],
                    raw_l[o + 1],
                    raw_l[o + 2],
                    raw_l[o + 3],
                ]));
                right.push(f32::from_le_bytes([
                    raw_r[o],
                    raw_r[o + 1],
                    raw_r[o + 2],
                    raw_r[o + 3],
                ]));
            }
            Ok(StereoBuffer {
                sample_rate,
                left,
                right,
            })
        })();

        if res.is_err() {
            // Reset broken daemon so the next preset respawns cleanly
            *guard = None;
        }
        res
    }
}

/// Lightweight `'static` `TargetOracle` bound to an already-loaded preset on a shared `Vst3DaemonPool`.
pub struct BoundVst3Oracle {
    pub label: String,
    pub pool: Arc<Vst3DaemonPool>,
}

impl TargetOracle for BoundVst3Oracle {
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
        self.pool
            .render_loaded(sample_rate, 120.0, total_frames, events)
    }

    fn render_with_bpm(
        &self,
        sample_rate: f32,
        total_frames: usize,
        bpm: f32,
        events: &[MidiEvent],
    ) -> Result<StereoBuffer, String> {
        self.pool
            .render_loaded(sample_rate, bpm, total_frames, events)
    }
}
