use std::ffi::CStr;

use simulacrum_abi::{
    wasm_synth_create, wasm_synth_destroy, wasm_synth_get_block_size, wasm_synth_last_error,
    wasm_synth_load_preset, wasm_synth_midi_event, wasm_synth_process, wasm_synth_process_32,
    wasm_synth_reseed, wasm_synth_set_concert_pitch, wasm_synth_set_mpe_mode,
    wasm_synth_set_polyphony, wasm_synth_set_sample_rate, wasm_synth_set_tuning_table,
    wasm_synth_source_info, ABI_BLOCK_SIZE,
};
use simulacrum_core::SimulacrumEngine;

#[test]
fn web_instrument_abi_v1_lifecycle_and_preset_roundtrip() {
    assert_eq!(wasm_synth_get_block_size(), ABI_BLOCK_SIZE);

    unsafe {
        let info = CStr::from_ptr(wasm_synth_source_info()).to_string_lossy();
        assert!(info.contains("MIT"), "unexpected source_info: {info}");

        let handle = wasm_synth_create(48_000.0);
        assert!(!handle.is_null());
        wasm_synth_set_polyphony(handle, 8);

        let patch = SimulacrumEngine::default_patch();
        let json = serde_json::to_vec(&patch).expect("serialize default PatchSpec");
        let ok = wasm_synth_load_preset(handle, json.as_ptr(), json.len() as i32);
        assert_eq!(ok, 1, "expected load_preset success");

        let err = CStr::from_ptr(wasm_synth_last_error()).to_string_lossy();
        assert!(err.is_empty(), "expected empty error, got: {err}");

        wasm_synth_midi_event(handle, 0x90, 60, 108);
        wasm_synth_midi_event(handle, 0x90, 67, 96);
        wasm_synth_midi_event(handle, 0xB0, 74, 90);

        let mut total_energy = 0.0f32;
        let mut out_l = [0.0f32; ABI_BLOCK_SIZE as usize];
        let mut out_r = [0.0f32; ABI_BLOCK_SIZE as usize];
        for _ in 0..16 {
            wasm_synth_process_32(handle, out_l.as_mut_ptr(), out_r.as_mut_ptr());
            for (&l, &r) in out_l.iter().zip(&out_r) {
                assert!(l.is_finite() && r.is_finite());
                total_energy += l * l + r * r;
            }
        }
        assert!(
            total_energy > 0.05,
            "expected audible stereo output, got {total_energy}"
        );

        wasm_synth_midi_event(handle, 0x80, 60, 0);
        wasm_synth_midi_event(handle, 0x80, 67, 0);

        // Variable block sizes (e.g. 17, 128, 480), MPE, microtonal tuning, reseed, and runtime sample-rate switching
        wasm_synth_set_sample_rate(handle, 352_800.0);
        wasm_synth_set_mpe_mode(handle, 1, 48.0);
        wasm_synth_set_concert_pitch(handle, 432.0);
        let mut custom_table = [0.0f32; 128];
        for (i, slot) in custom_table.iter_mut().enumerate() {
            *slot = (i as f32) * 0.5; // 24-TET quarter-tone scale
        }
        wasm_synth_set_tuning_table(handle, 440.0, custom_table.as_ptr());
        wasm_synth_reseed(handle, 12345);
        wasm_synth_midi_event(handle, 0x91, 64, 110);
        wasm_synth_midi_event(handle, 0xE1, 0, 80);
        for &frames in &[17usize, 128, 480] {
            let mut var_l = vec![0.0f32; frames];
            let mut var_r = vec![0.0f32; frames];
            wasm_synth_process(
                handle,
                var_l.as_mut_ptr(),
                var_r.as_mut_ptr(),
                frames as i32,
            );
            assert!(var_l.iter().all(|x| x.is_finite()));
            assert!(var_r.iter().all(|x| x.is_finite()));
        }
        wasm_synth_destroy(handle);
    }
}
