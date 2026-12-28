//! `simulacrum-abi`: `WEB_INSTRUMENT_ABI_V1` (`0x46574901`) FFI exports for native (`.so`/`.dylib`)
//! and WebAssembly (`wasm32-unknown-unknown` `AudioWorklet`) hosts.

#![allow(clippy::missing_safety_doc)]

use std::alloc::{alloc, dealloc, Layout};
use std::ffi::{c_char, c_void, CString};
use std::slice;
use std::sync::Mutex;

use simulacrum_core::{SimulacrumEngine, TuningTable};

pub const WEB_INSTRUMENT_ABI_V1: u32 = 0x4657_4901;
pub const ABI_BLOCK_SIZE: i32 = 32;

static LAST_ERROR: Mutex<Option<CString>> = Mutex::new(None);
static EMPTY_CSTR: &[u8] = b"\0";
static SOURCE_INFO: &[u8] = b"MIT https://github.com/signalsandsorcery/simulacrum-synth 0.1.0\0";

fn set_last_error(msg: &str) {
    if let Ok(mut guard) = LAST_ERROR.lock() {
        let clean = msg.replace('\0', " ");
        *guard = CString::new(clean).ok();
    }
}

fn clear_last_error() {
    if let Ok(mut guard) = LAST_ERROR.lock() {
        *guard = None;
    }
}

/// WebAssembly linear-memory allocator helper (prefixed with `wasm_synth_` on native to avoid libc symbol clashes,
/// and exported as `wasm_synth_alloc` / `wasm_synth_free` everywhere; on `wasm32` also exported as `malloc`/`free`).
#[no_mangle]
pub unsafe extern "C" fn wasm_synth_alloc(size: usize) -> *mut u8 {
    if size == 0 {
        return std::ptr::null_mut();
    }
    let total = size.saturating_add(8);
    let Ok(layout) = Layout::from_size_align(total, 8) else {
        return std::ptr::null_mut();
    };
    let raw = unsafe { alloc(layout) };
    if raw.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        *(raw as *mut usize) = total;
        raw.add(8)
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_free(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let raw = ptr.sub(8);
        let total = *(raw as *const usize);
        if let Ok(layout) = Layout::from_size_align(total, 8) {
            dealloc(raw, layout);
        }
    }
}

#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub unsafe extern "C" fn malloc(size: usize) -> *mut u8 {
    unsafe { wasm_synth_alloc(size) }
}

#[cfg(target_arch = "wasm32")]
#[no_mangle]
pub unsafe extern "C" fn free(ptr: *mut u8) {
    unsafe { wasm_synth_free(ptr) }
}

#[no_mangle]
pub extern "C" fn wasm_synth_get_block_size() -> i32 {
    ABI_BLOCK_SIZE
}

#[no_mangle]
pub extern "C" fn wasm_synth_create(sample_rate: f32) -> *mut c_void {
    if !sample_rate.is_finite() || sample_rate <= 0.0 {
        set_last_error("Invalid sample_rate");
        return std::ptr::null_mut();
    }
    clear_last_error();
    let boxed = Box::new(SimulacrumEngine::new(sample_rate));
    Box::into_raw(boxed) as *mut c_void
}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_destroy(handle: *mut c_void) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle as *mut SimulacrumEngine));
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_stage_asset(
    rel_path: *const c_char,
    bytes: *const u8,
    len: i32,
) -> i32 {
    if rel_path.is_null() || (len > 0 && bytes.is_null()) || len < 0 {
        set_last_error("Invalid asset arguments");
        return 0;
    }
    clear_last_error();
    1
}

#[no_mangle]
pub extern "C" fn wasm_synth_refresh_assets(_handle: *mut c_void) {}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_set_polyphony(handle: *mut c_void, polyphony_limit: i32) {
    if handle.is_null() || polyphony_limit < 1 {
        return;
    }
    let engine = unsafe { &mut *(handle as *mut SimulacrumEngine) };
    engine.set_polyphony(polyphony_limit as usize);
}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_load_preset(
    handle: *mut c_void,
    bytes: *const u8,
    len: i32,
) -> i32 {
    if handle.is_null() || bytes.is_null() || len <= 0 {
        set_last_error("Null handle or empty preset buffer");
        return 0;
    }
    let engine = unsafe { &mut *(handle as *mut SimulacrumEngine) };
    let slice = unsafe { slice::from_raw_parts(bytes, len as usize) };
    match engine.load_patch_bytes(slice) {
        Ok(()) => {
            clear_last_error();
            1
        }
        Err(e) => {
            set_last_error(&e);
            0
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_midi_event(
    handle: *mut c_void,
    status: u8,
    data1: u8,
    data2: u8,
) {
    if handle.is_null() {
        return;
    }
    let engine = unsafe { &mut *(handle as *mut SimulacrumEngine) };
    engine.midi_event(status, data1, data2);
}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_reseed(handle: *mut c_void, seed: u32) {
    if handle.is_null() {
        return;
    }
    let engine = unsafe { &mut *(handle as *mut SimulacrumEngine) };
    engine.reseed(seed);
}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_set_mpe_mode(
    handle: *mut c_void,
    enabled: i32,
    pitch_bend_range_semitones: f32,
) {
    if handle.is_null() {
        return;
    }
    let engine = unsafe { &mut *(handle as *mut SimulacrumEngine) };
    engine.set_mpe_mode(enabled != 0, pitch_bend_range_semitones);
}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_set_concert_pitch(handle: *mut c_void, a4_hz: f32) {
    if handle.is_null() || !a4_hz.is_finite() || a4_hz <= 0.0 {
        return;
    }
    let engine = unsafe { &mut *(handle as *mut SimulacrumEngine) };
    engine.set_concert_pitch_hz(a4_hz);
}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_set_tuning_table(
    handle: *mut c_void,
    a4_hz: f32,
    semitones_128: *const f32,
) {
    if handle.is_null() || semitones_128.is_null() || !a4_hz.is_finite() || a4_hz <= 0.0 {
        return;
    }
    let engine = unsafe { &mut *(handle as *mut SimulacrumEngine) };
    let slice = unsafe { slice::from_raw_parts(semitones_128, 128) };
    let mut table = TuningTable::equal_temperament(a4_hz);
    table.semitones.copy_from_slice(slice);
    engine.set_tuning_table(table);
}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_set_sample_rate(handle: *mut c_void, sample_rate: f32) {
    if handle.is_null() || !sample_rate.is_finite() || sample_rate <= 0.0 {
        set_last_error("Invalid handle or sample_rate");
        return;
    }
    clear_last_error();
    let engine = unsafe { &mut *(handle as *mut SimulacrumEngine) };
    engine.set_sample_rate(sample_rate);
}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_process(
    handle: *mut c_void,
    out_l: *mut f32,
    out_r: *mut f32,
    frames: i32,
) {
    if handle.is_null() || out_l.is_null() || out_r.is_null() || frames <= 0 {
        return;
    }
    let engine = unsafe { &mut *(handle as *mut SimulacrumEngine) };
    let n = frames as usize;
    let sl = unsafe { slice::from_raw_parts_mut(out_l, n) };
    let sr = unsafe { slice::from_raw_parts_mut(out_r, n) };
    engine.process_block(sl, sr);
}

#[no_mangle]
pub unsafe extern "C" fn wasm_synth_process_32(
    handle: *mut c_void,
    out_l: *mut f32,
    out_r: *mut f32,
) {
    if handle.is_null() || out_l.is_null() || out_r.is_null() {
        return;
    }
    let engine = unsafe { &mut *(handle as *mut SimulacrumEngine) };
    let sl = unsafe { slice::from_raw_parts_mut(out_l, ABI_BLOCK_SIZE as usize) };
    let sr = unsafe { slice::from_raw_parts_mut(out_r, ABI_BLOCK_SIZE as usize) };
    engine.process_block(sl, sr);
}

#[no_mangle]
pub extern "C" fn wasm_synth_last_error() -> *const c_char {
    if let Ok(guard) = LAST_ERROR.lock() {
        if let Some(ref cstr) = *guard {
            return cstr.as_ptr();
        }
    }
    EMPTY_CSTR.as_ptr() as *const c_char
}

#[no_mangle]
pub extern "C" fn wasm_synth_source_info() -> *const c_char {
    SOURCE_INFO.as_ptr() as *const c_char
}
