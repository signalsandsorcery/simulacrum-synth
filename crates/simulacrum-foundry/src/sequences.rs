//! Held-Out Musical MIDI Validation Sequences.
//!
//! Used strictly *after* patch compilation to test whether a compiled `PatchSpec`
//! reproduces the target synth's behavior across unseen pitches, velocities, chords,
//! legato slides, and rhythmic phrasing ("checking that all pitches and sequences produce the same output").

use crate::oracle::MidiEvent;

pub struct MusicalSequence {
    pub id: &'static str,
    pub description: &'static str,
    pub total_frames: usize,
    pub events: Vec<MidiEvent>,
}

/// 1. Held-out TB-303 style Acid Bassline (130 BPM, 16th-note groove across C2..D#3 with overlapping slides & >100 accents).
pub fn acid_bassline_sequence(sr: f32) -> MusicalSequence {
    let step = ((60.0 / 130.0 / 4.0) * sr) as usize; // ~115 ms per 16th note
                                                     // (step_idx, note, velocity, gate_steps_fraction_x100) -> >100 gate overlaps next step (= 303 slide!)
    let pattern: &[(usize, u8, u8, usize)] = &[
        (0, 36, 118, 55),  // C2 Accented staccato
        (1, 36, 82, 55),   // C2 normal
        (2, 48, 122, 125), // C3 Accented -> SLIDES into A#2!
        (3, 46, 88, 60),   // A#2
        (4, 36, 80, 55),   // C2
        (5, 39, 116, 125), // D#2 Accented -> SLIDES into F2!
        (6, 41, 86, 65),   // F2
        (7, 36, 76, 50),   // C2
        (8, 36, 120, 55),  // C2 Accent
        (9, 51, 124, 125), // D#3 High Accent -> SLIDES into C3!
        (10, 48, 90, 125), // C3 -> SLIDES into G2!
        (11, 43, 85, 60),  // G2
        (12, 36, 92, 55),  // C2
        (13, 46, 118, 60), // A#2 Accent
        (14, 44, 84, 55),  // G#2
        (15, 39, 88, 65),  // D#2
    ];

    let mut events = Vec::new();
    for &(idx, note, vel, gate_pct) in pattern {
        let on_f = idx * step;
        let off_f = on_f + (step * gate_pct) / 100;
        events.push(MidiEvent::note_on(on_f, note, vel));
        events.push(MidiEvent::note_off(off_f, note));
    }
    MusicalSequence {
        id: "acid_303_sequence",
        description: "16-step Acid Bassline (C2..D#3) with overlapping legato slides and >100 velocity accents",
        total_frames: 17 * step,
        events,
    }
}

/// 2. Held-out Polyphonic Synth Progression & Melody (Cm9 -> Abmaj7 -> Fm9 -> G7alt across C2..G5 with velocity shading).
pub fn poly_chord_progression(sr: f32) -> MusicalSequence {
    let ms = |m: f32| ((m * 0.001) * sr) as usize;
    let chords: &[(&[u8], &[u8], f32, f32)] = &[
        (&[48, 55, 58, 62, 67], &[86, 82, 88, 94, 102], 0.0, 620.0), // Cm9
        (&[44, 51, 56, 60, 67], &[84, 80, 86, 92, 98], 700.0, 1320.0), // Abmaj7
        (
            &[41, 48, 56, 60, 63],
            &[90, 84, 88, 96, 106],
            1400.0,
            2020.0,
        ), // Fm7
        (
            &[43, 50, 59, 62, 68],
            &[92, 88, 94, 100, 112],
            2100.0,
            2780.0,
        ), // G7b9
    ];

    let mut events = Vec::new();
    for &(notes, vels, t_on, t_off) in chords {
        for (i, &n) in notes.iter().enumerate() {
            // Slight 10ms human keyboard roll across chord voices
            let stagger = ms(i as f32 * 9.0);
            events.push(MidiEvent::note_on(ms(t_on) + stagger, n, vels[i]));
            events.push(MidiEvent::note_off(ms(t_off), n));
        }
    }
    MusicalSequence {
        id: "poly_chords_sequence",
        description:
            "4-chord polyphonic progression (Cm9 -> Abmaj7 -> Fm7 -> G7b9) with human voice stagger",
        total_frames: ms(3250.0),
        events,
    }
}

/// 3. Held-out Expressive Multi-Octave Arpeggio & Bell/EP Phrase (spans 3.5 octaves G2..D6 with wide velocity dynamics 42..122).
pub fn expressive_keys_phrase(sr: f32) -> MusicalSequence {
    let ms = |m: f32| ((m * 0.001) * sr) as usize;
    // (onset_ms, duration_ms, midi_note, velocity)
    let notes: &[(f32, f32, u8, u8)] = &[
        (0.0, 520.0, 48, 96),     // C3 bass anchor
        (0.0, 480.0, 60, 78),     // C4
        (160.0, 340.0, 63, 62),   // Eb4 soft
        (320.0, 360.0, 67, 88),   // G4 med
        (480.0, 540.0, 74, 116),  // D5 bright bell/tine accent
        (720.0, 300.0, 72, 70),   // C5
        (880.0, 280.0, 67, 52),   // G4 ghost note
        (1040.0, 620.0, 44, 102), // Ab2 low bass
        (1040.0, 580.0, 68, 94),  // Ab4
        (1220.0, 420.0, 75, 108), // Eb5
        (1420.0, 560.0, 79, 122), // G5 hard strike!
        (1700.0, 680.0, 55, 86),  // G3
        (1710.0, 670.0, 62, 82),  // D4
        (1720.0, 660.0, 67, 90),  // G4
        (1730.0, 650.0, 71, 98),  // B4
    ];

    let mut events = Vec::new();
    for &(on, dur, note, vel) in notes {
        events.push(MidiEvent::note_on(ms(on), note, vel));
        events.push(MidiEvent::note_off(ms(on + dur), note));
    }
    MusicalSequence {
        id: "expressive_keys_phrase",
        description: "Multi-octave expressive EP/Bell phrase (Ab2..G5) testing velocity-to-timbre dynamics (vel 52..122)",
        total_frames: ms(2750.0),
        events,
    }
}
