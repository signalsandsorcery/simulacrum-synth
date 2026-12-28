#!/usr/bin/env python3
"""
Sanitize a crawled Simulacrum preset library for distribution (`library/`).

Removes source synthesizer brand names from display titles, descriptions, and patch IDs
(rewriting IDs deterministically as `sim_<16-hex-of-source_sha256>`) while strictly preserving
`provenance.source_sha256` and `provenance.acoustic_fingerprint` (`afp1`) so incremental
re-crawls (`simulacrum crawl`) never re-import duplicate patches.

Usage:
  python3 scripts/sanitize-library.py --library library
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re


def clean_display_name(raw_name: str, source_synth: str) -> str:
    name = raw_name.strip()
    if source_synth and source_synth.lower() not in ("", "simulacrum", "external synth"):
        # Strip trailing "(SourceSynth · Bucket)" -> "(Bucket)" or "(SourceSynth)" -> ""
        pattern_with_bucket = re.compile(
            rf"\(\s*{re.escape(source_synth)}\s*[·\-:]\s*([^)]+)\)", re.IGNORECASE
        )
        name = pattern_with_bucket.sub(r"(\1)", name)
        pattern_plain = re.compile(rf"\s*\(\s*{re.escape(source_synth)}\s*\)", re.IGNORECASE)
        name = pattern_plain.sub("", name)
    return re.sub(r"\s{2,}", " ", name).strip() or "Untitled Patch"


def sanitize_library(lib_dir: pathlib.Path) -> None:
    manifest_path = lib_dir / "preset-manifest.json"
    desktop_path = lib_dir / "desktop-category-manifest.json"
    patches_dir = lib_dir / "patches"
    if not manifest_path.is_file():
        raise SystemExit(f"Missing {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    presets = manifest.get("presets", [])
    used_ids: set[str] = set()
    id_remap: dict[str, str] = {}

    for entry in presets:
        old_id = entry.get("id", "")
        old_rel = entry.get("patchFile") or f"patches/{old_id}.json"
        old_file = lib_dir / old_rel
        if not old_file.is_file():
            continue

        patch = json.loads(old_file.read_text(encoding="utf-8"))
        prov = patch.get("provenance") or {}
        src_synth = str(prov.get("source_synth") or entry.get("sourceSynth") or "")
        sha = str(prov.get("source_sha256") or entry.get("sourceSha256") or "")
        if not sha:
            sha = hashlib.sha256(old_file.read_bytes()).hexdigest()

        base_id = f"sim_{sha[:16]}"
        new_id = base_id
        suffix = 2
        while new_id in used_ids:
            new_id = f"{base_id}_{suffix}"
            suffix += 1
        used_ids.add(new_id)
        id_remap[old_id] = new_id

        clean_name = clean_display_name(str(patch.get("name") or entry.get("name") or ""), src_synth)
        buckets = prov.get("desktop_categories") or entry.get("desktopCategories") or []
        bucket_label = buckets[0] if buckets else str(patch.get("category") or entry.get("category") or "Synth")

        patch["name"] = clean_name
        prov["source_synth"] = "Simulacrum"
        prov["source_sha256"] = sha
        patch["provenance"] = prov

        new_rel = f"patches/{new_id}.json"
        new_file = lib_dir / new_rel
        patches_dir.mkdir(parents=True, exist_ok=True)
        new_file.write_text(json.dumps(patch, indent=2) + "\n", encoding="utf-8")
        if old_file.resolve() != new_file.resolve() and old_file.exists():
            old_file.unlink()

        entry["id"] = new_id
        entry["patchFile"] = new_rel
        entry["sourceSynth"] = "Simulacrum"
        entry["sourceSha256"] = sha
        if re.search(rf"\({re.escape(bucket_label)}\)$", clean_name):
            entry["name"] = clean_name
        else:
            entry["name"] = f"{clean_name} ({bucket_label})"
        if "description" in entry:
            entry["description"] = f"{bucket_label} patch"

    manifest["sourceSynth"] = "Simulacrum"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if desktop_path.is_file():
        desktop = json.loads(desktop_path.read_text(encoding="utf-8"))
        for items in desktop.get("buckets", {}).values():
            for item in items:
                old_id = item.get("id", "")
                if old_id in id_remap:
                    new_id = id_remap[old_id]
                    item["id"] = new_id
                    item["patchFile"] = f"patches/{new_id}.json"
                src_synth = str(item.get("sourceSynth") or "")
                item["name"] = clean_display_name(str(item.get("name") or ""), src_synth)
                item["sourceSynth"] = "Simulacrum"
        desktop_path.write_text(json.dumps(desktop, indent=2) + "\n", encoding="utf-8")

    print(f"Sanitized {len(used_ids)} patches in {lib_dir} (SHA-256 + afp1 deduplication preserved).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanitize a Simulacrum preset library.")
    parser.add_argument("--library", type=pathlib.Path, default=pathlib.Path("library"))
    args = parser.parse_args()
    sanitize_library(args.library)


if __name__ == "__main__":
    main()
