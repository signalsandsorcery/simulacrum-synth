#!/usr/bin/env -S uv run --with pedalboard python3
"""
macOS / Linux VST3 & AudioUnit Oracle Bridge for `simulacrum-foundry` (`--oracle-cmd`).

Allows pointing `simulacrum compile` at any installed desktop `.vst3` or macOS `.component`
instrument plugin via Spotify's `pedalboard` (`uv pip install pedalboard mido`):

Usage:
  cargo run --release -p simulacrum-foundry -- compile \
    --name "Cloned Brass" \
    --category "Brass" \
    --oracle-cmd ./scripts/pedalboard_vst_oracle.py \
    --preset "/Library/Audio/Plug-Ins/VST3/Surge XT.vst3::/path/to/patch.fxp" \
    --out-patch patches/cloned_brass.json
"""

import json
import os
import pathlib
import sys


def main() -> int:
    if len(sys.argv) < 6:
        print(
            "Usage: pedalboard_vst_oracle.py <plugin_path[::preset_path]> <events.json> <out.wav> <sample_rate> <total_frames>",
            file=sys.stderr,
        )
        return 2

    spec_arg = sys.argv[1]
    events_path = pathlib.Path(sys.argv[2])
    out_wav_path = pathlib.Path(sys.argv[3])
    sample_rate = float(sys.argv[4])
    total_frames = int(sys.argv[5])

    if "::" in spec_arg:
        plugin_path, preset_path = spec_arg.split("::", 1)
    else:
        plugin_path, preset_path = spec_arg, None

    from pedalboard import load_plugin
    from pedalboard.io import AudioFile

    inst = load_plugin(plugin_path)
    probe_bpm = os.environ.get("SIMULACRUM_PROBE_BPM")
    if probe_bpm and hasattr(inst, "tempo"):
        try:
            inst.tempo = float(probe_bpm)
        except Exception:
            pass
    if preset_path:
        raw = pathlib.Path(preset_path).read_bytes()
        if hasattr(inst, "raw_data"):
            inst.raw_data = raw
        elif hasattr(inst, "load_preset"):
            inst.load_preset(preset_path)

    events = json.loads(events_path.read_text())
    midi_messages = [
        (bytes([int(e["status"]) & 0xFF, int(e["data1"]) & 0x7F, int(e["data2"]) & 0x7F]), float(e["frame"]) / sample_rate)
        for e in events
    ]

    duration_s = float(total_frames) / sample_rate
    audio = inst(
        midi_messages,
        duration=duration_s,
        sample_rate=sample_rate,
        num_channels=2,
    )

    with AudioFile(str(out_wav_path), "w", samplerate=sample_rate, num_channels=audio.shape[0]) as f:
        f.write(audio[:, :total_frames])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
