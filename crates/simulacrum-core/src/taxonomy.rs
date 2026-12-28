//! Signals & Sorcery Official Preset Category Taxonomy, Register Splitting (`-Low`/`-Hi`),
//! Canonical `InstrumentType` Roles, and FIPS 180-4 SHA-256 + Perceptual Patch Identity Signatures.
//!
//! Mirrors Studio's single sources of truth:
//! - `sas-app/src/music-engine/constants/preset-categories.ts` (`OFFICIAL_PRESET_CATEGORIES` — 24 base categories)
//! - `sas-app/src/music-engine/services/note-range-analyzer.ts` (`ROLE_CUTOFFS`, `NON_SPLIT_ROLES` — 44 Desktop buckets)
//! - `sas-app/src/music-engine/constants/instrument-classification.ts` (`PRESET_CATEGORY_TO_INSTRUMENT` — Web/track `role`)

use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use serde::{Deserialize, Serialize};

/// The 24 official Signals & Sorcery base preset categories (`OFFICIAL_PRESET_CATEGORIES`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SandsPresetCategory {
    #[serde(rename = "808s")]
    Eights08s,
    Atmospheres,
    Basses,
    Bells,
    Brass,
    Drones,
    FX,
    Guitars,
    Hats,
    Keys,
    Kicks,
    Mallets,
    Organs,
    Pads,
    Percussion,
    Pianos,
    Plucks,
    Rhythms,
    Snares,
    Soundscapes,
    Strings,
    Synths,
    Vocals,
    Winds,
}

pub const ALL_SANDS_CATEGORIES: [SandsPresetCategory; 24] = [
    SandsPresetCategory::Eights08s,
    SandsPresetCategory::Atmospheres,
    SandsPresetCategory::Basses,
    SandsPresetCategory::Bells,
    SandsPresetCategory::Brass,
    SandsPresetCategory::Drones,
    SandsPresetCategory::FX,
    SandsPresetCategory::Guitars,
    SandsPresetCategory::Hats,
    SandsPresetCategory::Keys,
    SandsPresetCategory::Kicks,
    SandsPresetCategory::Mallets,
    SandsPresetCategory::Organs,
    SandsPresetCategory::Pads,
    SandsPresetCategory::Percussion,
    SandsPresetCategory::Pianos,
    SandsPresetCategory::Plucks,
    SandsPresetCategory::Rhythms,
    SandsPresetCategory::Snares,
    SandsPresetCategory::Soundscapes,
    SandsPresetCategory::Strings,
    SandsPresetCategory::Synths,
    SandsPresetCategory::Vocals,
    SandsPresetCategory::Winds,
];

impl SandsPresetCategory {
    /// Exact official string used in Studio `OFFICIAL_PRESET_CATEGORIES`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Eights08s => "808s",
            Self::Atmospheres => "Atmospheres",
            Self::Basses => "Basses",
            Self::Bells => "Bells",
            Self::Brass => "Brass",
            Self::Drones => "Drones",
            Self::FX => "FX",
            Self::Guitars => "Guitars",
            Self::Hats => "Hats",
            Self::Keys => "Keys",
            Self::Kicks => "Kicks",
            Self::Mallets => "Mallets",
            Self::Organs => "Organs",
            Self::Pads => "Pads",
            Self::Percussion => "Percussion",
            Self::Pianos => "Pianos",
            Self::Plucks => "Plucks",
            Self::Rhythms => "Rhythms",
            Self::Snares => "Snares",
            Self::Soundscapes => "Soundscapes",
            Self::Strings => "Strings",
            Self::Synths => "Synths",
            Self::Vocals => "Vocals",
            Self::Winds => "Winds",
        }
    }

    /// Canonical Studio `InstrumentType` track role (`PRESET_CATEGORY_TO_INSTRUMENT` in `instrument-classification.ts`).
    pub const fn instrument_role(self) -> &'static str {
        match self {
            Self::Basses => "bass",
            Self::Keys | Self::Organs | Self::Pianos => "keys",
            Self::Synths => "lead",
            Self::Pads | Self::Drones => "pads",
            Self::Strings => "strings",
            Self::Brass => "brass",
            Self::Winds => "winds",
            Self::Bells | Self::Mallets => "bells",
            Self::Guitars | Self::Plucks => "plucked",
            Self::Atmospheres | Self::Soundscapes => "atmospheres",
            Self::FX => "fx",
            Self::Vocals => "vocals",
            Self::Percussion | Self::Rhythms => "perc",
            Self::Eights08s => "808s",
            Self::Kicks => "kicks",
            Self::Snares => "snares",
            Self::Hats => "hats",
        }
    }

    /// True if Studio splits this category into `-Low` and `-Hi` register buckets (`NON_SPLIT_ROLES` are unsplit).
    pub const fn is_split_by_range(self) -> bool {
        !matches!(
            self,
            Self::Eights08s | Self::Hats | Self::Kicks | Self::Snares
        )
    }

    /// MIDI note cutoff separating `-Low` (`< cutoff`) from `-Hi` (`>= cutoff`), matching `ROLE_CUTOFFS`.
    pub const fn midi_cutoff(self) -> u8 {
        match self {
            Self::Basses => 41,                // F2
            Self::Drones => 48,                // C3
            Self::Pads => 66,                  // F#4
            Self::Bells | Self::Mallets => 72, // C5
            _ => 60,                           // C4
        }
    }

    /// Builds the unified preset category key (24 unsplit `OFFICIAL_PRESET_CATEGORIES`).
    pub fn desktop_categories(self, _registers: &[RegisterRange]) -> Vec<String> {
        vec![self.as_str().to_string()]
    }
}

/// Register suitability matching Studio's `-Low` / `-Hi` preset split.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum RegisterRange {
    Low,
    Hi,
}

/// Signals & Sorcery categorization + two-tier deduplication provenance embedded inside `PatchSpec`.
/// Signals & Sorcery categorization + three-tier obfuscated deduplication provenance embedded inside `PatchSpec`.
///
/// All source synthesizer identifiers and original patch names are stored exclusively as domain-separated SHA-256 hashes
/// so shipped public patches and manifests never expose third-party synthesizer names while preserving 100% deterministic
/// incremental deduplication across future preset imports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PatchProvenance {
    /// Canonical official S&S base category (one of the 24 `OFFICIAL_PRESET_CATEGORIES`).
    pub sands_category: SandsPresetCategory,
    /// Canonical Studio `InstrumentType` track role (`bass`, `pads`, `keys`, `lead`, `plucked`, etc.).
    pub role: String,
    /// Legacy register field (omitted on new patches; deserializes older patch files cleanly).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub registers: Vec<RegisterRange>,
    /// Legacy desktop bucket field (omitted on new patches; deserializes older patch files cleanly).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub desktop_categories: Vec<String>,
    /// Obfuscated source synthesizer identifier: `"s1_" || SHA-256("simulacrum:synth-id:v1\0" || canonical_synth_id)[..16]`.
    #[serde(default)]
    pub source_synth_hash: String,
    /// Hashed `(synth + category + original_patch_name)` signature:
    /// `SHA-256("simulacrum:sig:v1\0" || source_synth_hash || "\0" || sands_category_lower || "\0" || raw_patch_name_lower)`.
    #[serde(default)]
    pub signature_sha256: String,
    /// Tier-1 exact content signature: `SHA-256("simulacrum:source:v1\0" || canonical_synth_id || "\0" || raw_preset_bytes)`.
    /// Independent of `category` and filename so moving or re-categorizing a preset never creates a duplicate.
    pub source_sha256: String,
    /// Tier-2 deterministic perceptual fingerprint (`"afp1:<16-hex-simhash>:<32-hex-erb16>:<8-hex-env>"`) computed from active probes.
    /// Catches identical sounds re-saved across different host/plugin wrapper formats (`.fxp` vs `.vstpreset`).
    pub acoustic_fingerprint: String,
}

/// Normalizes a synthesizer name (e.g. `"Xfer Serum VST3"`, `"Surge XT.vst3"`) to a stable canonical ID (`"serum"`, `"surge-xt"`).
pub fn canonicalize_synth_id(raw: &str) -> String {
    let lower = raw.trim().to_ascii_lowercase();
    let stripped = lower
        .trim_end_matches(".vst3")
        .trim_end_matches(".component")
        .trim_end_matches(".dylib")
        .trim_end_matches(".so")
        .trim_end_matches(".dll");

    // Collapse well-known vendor/library wrappers to clean canonical synth slugs
    if stripped.contains("serum") {
        return "serum".to_string();
    }
    if stripped.contains("surge") {
        return "surge-xt".to_string();
    }
    if stripped.contains("open303") || stripped.contains("tb-303") || stripped.contains("tb303") {
        return "open303".to_string();
    }
    if stripped.contains("msfa") || stripped.contains("dx7") || stripped.contains("dexed") {
        return "msfa-dx7".to_string();
    }
    if stripped.contains("obxf") || stripped.contains("ob-xf") || stripped.contains("ob-xd") {
        return "ob-xf".to_string();
    }
    if stripped.contains("diva") {
        return "diva".to_string();
    }
    if stripped.contains("vital") {
        return "vital".to_string();
    }
    if stripped.contains("plaits") || stripped.contains("eurorack") {
        return "plaits".to_string();
    }

    let mut slug = String::with_capacity(stripped.len());
    let mut prev_dash = false;
    for ch in stripped.chars() {
        if ch.is_ascii_alphanumeric() {
            slug.push(ch);
            prev_dash = false;
        } else if !prev_dash && !slug.is_empty() {
            slug.push('-');
            prev_dash = true;
        }
    }
    let clean = slug.trim_matches('-').to_string();
    if clean.is_empty() {
        "unknown-synth".to_string()
    } else {
        clean
    }
}

/// Computes an obfuscated deterministic hash of a canonical synthesizer ID (`"s1_<16-hex>"`).
/// Accepts either a raw/canonical synth name (`"Xfer Serum"`, `"diva"`) or an existing `"s1_<16-hex>"` hash idempotently.
pub fn compute_synth_id_hash(synth_id_or_hash: &str) -> String {
    let trimmed = synth_id_or_hash.trim();
    if trimmed.len() == 19
        && trimmed.starts_with("s1_")
        && trimmed[3..].chars().all(|c| c.is_ascii_hexdigit())
    {
        return trimmed.to_ascii_lowercase();
    }
    let synth_id = canonicalize_synth_id(trimmed);
    let mut hasher = Sha256::new();
    hasher.update(b"simulacrum:synth-id:v1\0");
    hasher.update(synth_id.as_bytes());
    let digest = hex_encode(&hasher.finalize());
    format!("s1_{}", &digest[..16])
}

/// Computes the deterministic `(synth + category + patch_name)` SHA-256 deduplication signature.
pub fn compute_patch_signature_sha256(
    synth_id_or_hash: &str,
    sands_category: &str,
    raw_patch_name: &str,
) -> String {
    let synth_hash = compute_synth_id_hash(synth_id_or_hash);
    let cat_norm = sands_category.trim().to_ascii_lowercase();
    let name_norm = raw_patch_name.trim().to_ascii_lowercase();
    let mut hasher = Sha256::new();
    hasher.update(b"simulacrum:sig:v1\0");
    hasher.update(synth_hash.as_bytes());
    hasher.update(b"\0");
    hasher.update(cat_norm.as_bytes());
    hasher.update(b"\0");
    hasher.update(name_norm.as_bytes());
    hex_encode(&hasher.finalize())
}

/// Computes the obfuscated deterministic preset ID (`"sim_<16-hex>"`) from `source_sha256`.
pub fn compute_obfuscated_preset_id(source_sha256: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"simulacrum:preset-id:v1\0");
    hasher.update(source_sha256.trim().to_ascii_lowercase().as_bytes());
    let digest = hex_encode(&hasher.finalize());
    format!("sim_{}", &digest[..16])
}

fn replace_case_insensitive(input: &str, needle: &str, replacement: &str) -> String {
    let needle_lower = needle.to_ascii_lowercase();
    if needle_lower.is_empty() {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut cursor = 0usize;
    let lower = input.to_ascii_lowercase();
    while let Some(rel) = lower[cursor..].find(&needle_lower) {
        let start = cursor + rel;
        out.push_str(&input[cursor..start]);
        out.push_str(replacement);
        cursor = start + needle.len();
    }
    out.push_str(&input[cursor..]);
    out
}

/// Scrubs third-party synthesizer/vendor names from public display titles while preserving musical descriptors.
pub fn sanitize_public_patch_name(raw_name: &str) -> String {
    let mut s = raw_name.trim().to_string();
    for (needle, repl) in [
        ("Stra Diva Rius", "Stradivarius"),
        ("StraDIVAri", "Stradivari"),
        ("SerumOfGod", "SynthOfGod"),
        ("Surge XT", "Wave"),
        ("OB-Xf", "Analog"),
        ("OBXf", "Analog"),
        ("Open303", "Acid"),
        ("MSFA", "FM"),
        ("DX7", "FM"),
        ("u-he", "Classic"),
        ("Xfer", "Modern"),
        ("Diva", "Prima"),
        ("Serum", "Synth"),
        ("Surge", "Wave"),
        ("Vital", "Spectral"),
    ] {
        if s.to_ascii_lowercase()
            .contains(&needle.to_ascii_lowercase())
        {
            s = replace_case_insensitive(&s, needle, repl);
        }
    }
    let collapsed = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        "Untitled Patch".to_string()
    } else {
        collapsed
    }
}

/// Computes the Tier-1 pre-probe deduplication signature:
/// `SHA-256("simulacrum:source:v1\0" || canonical_synth_id || "\0" || raw_preset_bytes)`.
///
/// Deliberately excludes `category` and file path so moving a preset file or updating category mapping
/// never causes duplicate imports.
pub fn compute_source_preset_sha256(synth_id_or_name: &str, raw_preset_bytes: &[u8]) -> String {
    let synth_id = canonicalize_synth_id(synth_id_or_name);
    let mut hasher = Sha256::new();
    hasher.update(b"simulacrum:source:v1\0");
    hasher.update(synth_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(raw_preset_bytes);
    hex_encode(&hasher.finalize())
}

/// Maps an external preset's raw category, folder/bank path, and patch name to an official
/// `SandsPresetCategory` if textual metadata gives a confident match (returning `None` when
/// metadata is generic like `"Polysynth"`, `"Monosynth"`, `"Synth"`, `"Init"`, or `"User"` so
/// acoustic forensics can classify or refine it).
pub fn match_metadata_to_sands_category(
    raw_category: &str,
    folder_hint: &str,
    patch_name: &str,
) -> Option<SandsPresetCategory> {
    // 1. Check explicit exact or hierarchical `Main:Sub` match on `raw_category` first (unless generic synth label)
    if let Some(cat) = match_category_expression(raw_category, false) {
        return Some(cat);
    }

    // 2. Check authoritative commercial role prefixes first (`BA `, `PD `, `FX `, `808 `, `KD `, `SD `, `HH `)
    //    so e.g. `"BA Analog Pluck"` stays `Basses` and `"PD Bell Pad"` stays `Pads`.
    for text in [patch_name, folder_hint] {
        if let Some((cat, true)) = match_commercial_prefix(text) {
            return Some(cat);
        }
    }

    // 3. Check specific instrument nouns in `patch_name` BEFORE generic prefixes (`SY `, `KY `, `PL `, `PR `)
    //    and compound folders (so `"SY AnalogBrass"` -> `Brass`, `"KY punchOrgan"` -> `Organs`,
    //    `"PR 808 Kick Circuit"` -> `808s`, `"PL Big Bells"` -> `Bells`, `"Marimba"` -> `Mallets`).
    if let Some(cat) = match_keywords_in_phrase(patch_name) {
        return Some(cat);
    }

    // 4. Check generic commercial prefixes (`SY `, `LD `, `PL `, `KY `, `PR `, `ARP `, `SEQ `, `HV `)
    for text in [patch_name, folder_hint] {
        if let Some((cat, _)) = match_commercial_prefix(text) {
            return Some(cat);
        }
    }

    // 5. Check folder segments (e.g. `patches_factory/E. Pianos/Crystal Tines.dx7` or `1 BASS` or `4 DREAM SYNTH`)
    for seg in folder_hint.split(['/', '\\', ':']) {
        if let Some(cat) = match_single_category_token(seg, false) {
            return Some(cat);
        }
    }

    // 6. Fallback keyword scan across folder path, then generic `"Synth"` / `"Lead"` on `raw_category`
    if let Some(cat) = match_keywords_in_phrase(folder_hint) {
        return Some(cat);
    }
    match_category_expression(raw_category, true)
}

/// Parses single tokens as well as u-he Diva comma-separated `Main:Sub` category lists
/// (e.g. `"Keys:Organs"`, `"Keys:Brass"`, `"Pads:Strings"`, `"Seq+Arp:Basslines"`),
/// preferring specific `:Sub` instrument tags before falling back to `Main`.
fn match_category_expression(
    raw_category: &str,
    allow_generic_synth: bool,
) -> Option<SandsPresetCategory> {
    let trimmed = raw_category.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(cat) = match_single_category_token(trimmed, allow_generic_synth) {
        return Some(cat);
    }
    // Pass 1: check specific `:Sub` tokens across comma-separated `Main:Sub` items
    // (preserving `Basses` when `Main` is explicitly `Bass`, e.g. `"Bass:Plucks"` or `"Bass:Rhythmic"`).
    for item in trimmed.split(',') {
        if let Some((main_p, sub)) = item.split_once(':') {
            if main_p.trim().eq_ignore_ascii_case("bass") {
                return Some(SandsPresetCategory::Basses);
            }
            if let Some(cat) = match_single_category_token(sub, false) {
                return Some(cat);
            }
        }
    }
    // Pass 2: check `Main` tokens across comma-separated items
    for item in trimmed.split(',') {
        let main_part = item.split(':').next().unwrap_or(item);
        if let Some(cat) = match_single_category_token(main_part, allow_generic_synth) {
            return Some(cat);
        }
    }
    None
}

/// Returns `(category, is_authoritative_primary_role)`.
fn match_commercial_prefix(text: &str) -> Option<(SandsPresetCategory, bool)> {
    let trimmed = text.trim();
    let first_tok: String = trimmed
        .chars()
        .take_while(|c| c.is_ascii_alphanumeric())
        .collect();
    let rest = &trimmed[first_tok.len()..];
    let explicit_punct_sep =
        rest.starts_with(" -") || rest.starts_with('-') || rest.starts_with('_');
    let bare_space_sep = first_tok.len() <= 3
        && first_tok
            .chars()
            .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        && rest.starts_with(' ');
    if !explicit_punct_sep && !bare_space_sep {
        return None;
    }

    let tok = first_tok.to_ascii_lowercase();
    // Guard against 2-letter u-he sound-designer author initials (`BS `, `AT `, `SC `, `ST `, `BL `)
    // when separated only by a space (`"BS Deep Space Diva"` = BrontoScorpio, not Bass).
    if bare_space_sep
        && !explicit_punct_sep
        && matches!(tok.as_str(), "bs" | "at" | "sc" | "st" | "bl")
    {
        return None;
    }

    match tok.as_str() {
        "ba" | "bs" | "bas" | "mid" => Some((SandsPresetCategory::Basses, true)),
        "808" => Some((SandsPresetCategory::Eights08s, true)),
        "pd" | "pad" => Some((SandsPresetCategory::Pads, true)),
        "fx" | "sfx" => Some((SandsPresetCategory::FX, true)),
        "kd" | "kck" => Some((SandsPresetCategory::Kicks, true)),
        "sd" | "snr" => Some((SandsPresetCategory::Snares, true)),
        "hh" | "hat" => Some((SandsPresetCategory::Hats, true)),
        "drn" => Some((SandsPresetCategory::Drones, true)),
        "ld" | "lead" | "hv" => Some((SandsPresetCategory::Synths, false)),
        "pl" | "plk" => Some((SandsPresetCategory::Plucks, false)),
        "ky" | "key" | "ep" | "chd" => Some((SandsPresetCategory::Keys, false)),
        "pn" | "pno" => Some((SandsPresetCategory::Pianos, false)),
        "org" => Some((SandsPresetCategory::Organs, false)),
        "br" | "brs" => Some((SandsPresetCategory::Brass, false)),
        "st" | "str" => Some((SandsPresetCategory::Strings, false)),
        "bl" | "bel" => Some((SandsPresetCategory::Bells, false)),
        "ml" | "mal" => Some((SandsPresetCategory::Mallets, false)),
        "gt" | "gtr" => Some((SandsPresetCategory::Guitars, false)),
        "wn" | "wnd" | "fl" => Some((SandsPresetCategory::Winds, false)),
        "vo" | "vx" | "vox" | "chr" => Some((SandsPresetCategory::Vocals, false)),
        "at" | "atm" | "amb" => Some((SandsPresetCategory::Atmospheres, false)),
        "sc" | "scp" => Some((SandsPresetCategory::Soundscapes, false)),
        "arp" | "seq" | "sq" => Some((SandsPresetCategory::Synths, false)),
        "rhy" => Some((SandsPresetCategory::Rhythms, false)),
        "prc" | "perc" | "pr" => Some((SandsPresetCategory::Percussion, false)),
        "sy" | "syn" | "saw" => Some((SandsPresetCategory::Synths, false)),
        _ => None,
    }
}

fn match_single_category_token(
    raw: &str,
    allow_generic_synth: bool,
) -> Option<SandsPresetCategory> {
    let norm = raw.trim().to_ascii_lowercase().replace(['_', '-'], " ");
    let base = norm
        .strip_suffix(" hi")
        .or_else(|| norm.strip_suffix(" low"))
        .unwrap_or(&norm)
        .trim();
    // Strip leading u-he / Diva numbered folder prefixes like "1 Bass", "2 Leads", "5 Sequences"
    let base = base.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ' ');
    if base.is_empty() {
        return None;
    }

    // Exact official / common singular-plural & Studio alias table
    match base {
        "808" | "808s" | "tr 808" | "808 bass" | "sub 808" => Some(SandsPresetCategory::Eights08s),
        "atmosphere" | "atmospheres" | "ambient" | "cinematic" => {
            Some(SandsPresetCategory::Atmospheres)
        }
        "bass" | "basses" | "bass (hard)" | "basslines" | "bassline" | "fm basses" | "sub"
        | "sub bass" | "reese" | "acid bass" => Some(SandsPresetCategory::Basses),
        "bell" | "bells" | "chime" | "chimes" | "bells & mallets" | "bells and mallets" => {
            Some(SandsPresetCategory::Bells)
        }
        "brass" | "brasses" | "fm brass" | "horns" | "synth brass" => {
            Some(SandsPresetCategory::Brass)
        }
        "drone" | "drones" => Some(SandsPresetCategory::Drones),
        "fx"
        | "sfx"
        | "effect"
        | "effects"
        | "fx & hits"
        | "experiment"
        | "experimental"
        | "experimental fx (a h)"
        | "experimental fx (i z)"
        | "second nature fx"
        | "sound effects"
        | "riser"
        | "risers"
        | "impacts"
        | "sweeps" => Some(SandsPresetCategory::FX),
        "guitar" | "guitars" => Some(SandsPresetCategory::Guitars),
        "hat" | "hats" | "hihat" | "hihats" | "hi hat" | "hi hats" => {
            Some(SandsPresetCategory::Hats)
        }
        "key" | "keys" | "keyboard" | "keyboards" | "ep" | "e. piano" | "e. pianos"
        | "electric piano" | "electric pianos" | "rhodes" | "wurli" | "wurlitzer" | "clav"
        | "clavinet" | "chord" | "chords" => Some(SandsPresetCategory::Keys),
        "kick" | "kicks" | "bass drum" => Some(SandsPresetCategory::Kicks),
        "mallet" | "mallets" | "marimba" | "vibraphone" | "xylophone" | "kalimba" => {
            Some(SandsPresetCategory::Mallets)
        }
        "organ" | "organs" | "hammond" | "b3" => Some(SandsPresetCategory::Organs),
        "pad" | "pads" | "warm pad" | "lush pads" | "pads & strings" | "pads and strings"
        | "pads & colours" | "dream synth" => Some(SandsPresetCategory::Pads),
        "perc" | "percussion" | "drum" | "drums" | "toms" => Some(SandsPresetCategory::Percussion),
        "piano" | "pianos" | "grand piano" | "acoustic piano" | "upright piano" => {
            Some(SandsPresetCategory::Pianos)
        }
        "pluck" | "plucks" | "plucked" | "percussive" | "plucks & clavs" | "plucks and clavs"
        | "harp" | "pizzicato" => Some(SandsPresetCategory::Plucks),
        "rhythm" | "rhythms" | "rhythmic" => Some(SandsPresetCategory::Rhythms),
        "sequence" | "sequences" | "seq" | "seq+arp" | "arp" | "arps" | "arpeggio"
        | "arpeggios" => Some(SandsPresetCategory::Synths),
        "snare" | "snares" | "clap" | "claps" => Some(SandsPresetCategory::Snares),
        "soundscape" | "soundscapes" | "texture" | "textures" => {
            Some(SandsPresetCategory::Soundscapes)
        }
        "string" | "strings" | "orchestral strings" | "ensemble" | "string ensemble" => {
            Some(SandsPresetCategory::Strings)
        }
        "vocal" | "vocals" | "voice" | "voices" | "vox" | "choir" | "choirs" | "vocoder" => {
            Some(SandsPresetCategory::Vocals)
        }
        "wind" | "winds" | "woodwind" | "woodwinds" | "flute" | "flutes" | "reed" | "reeds"
        | "sax" | "saxophone" | "clarinet" => Some(SandsPresetCategory::Winds),
        "lead" | "leads" | "fm leads" => Some(SandsPresetCategory::Synths),
        "synth" | "synths" if allow_generic_synth => Some(SandsPresetCategory::Synths),
        _ => None,
    }
}

fn split_camel_and_words(phrase: &str) -> Vec<String> {
    let mut spaced = String::with_capacity(phrase.len() + 8);
    let mut prev_lower = false;
    for ch in phrase.chars() {
        if ch.is_ascii_uppercase() && prev_lower {
            spaced.push(' ');
        }
        spaced.push(ch.to_ascii_lowercase());
        prev_lower = ch.is_ascii_lowercase();
    }
    spaced
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn match_keywords_in_phrase(phrase: &str) -> Option<SandsPresetCategory> {
    let owned_words = split_camel_and_words(phrase);
    let words: Vec<&str> = owned_words.iter().map(String::as_str).collect();
    let has_word = |targets: &[&str]| words.iter().any(|w| targets.contains(w));

    // Order from most specific acoustic nouns to broader synth roles:
    if has_word(&["808", "808s", "tr808"]) {
        return Some(SandsPresetCategory::Eights08s);
    }
    if has_word(&["kick", "kicks", "kicking", "bd"]) {
        return Some(SandsPresetCategory::Kicks);
    }
    if has_word(&["snare", "snares", "clap", "rimshot"]) {
        return Some(SandsPresetCategory::Snares);
    }
    if has_word(&["hihat", "hat", "hats", "openhat", "closedhat"]) {
        return Some(SandsPresetCategory::Hats);
    }
    if has_word(&[
        "marimba",
        "vibraphone",
        "vibes",
        "xylophone",
        "kalimba",
        "glockenspiel",
        "mallet",
        "mallets",
        "mallety",
    ]) {
        return Some(SandsPresetCategory::Mallets);
    }
    if has_word(&[
        "bell", "bells", "chime", "chimes", "tubular", "carillon", "gong",
    ]) {
        return Some(SandsPresetCategory::Bells);
    }
    if has_word(&[
        "rhodes",
        "tine",
        "tines",
        "wurli",
        "wurly",
        "wurlitzer",
        "clav",
        "clavinet",
        "ep",
        "epiano",
    ]) {
        return Some(SandsPresetCategory::Keys);
    }
    if has_word(&[
        "organ", "organs", "drawbar", "hammond", "leslie", "b3", "gammond",
    ]) {
        return Some(SandsPresetCategory::Organs);
    }
    if has_word(&["piano", "pianos", "grand", "upright"]) && !has_word(&["bass", "ep"]) {
        return Some(SandsPresetCategory::Pianos);
    }
    if has_word(&[
        "guitar", "guitars", "strat", "nylon", "banjo", "mandolin", "sitar",
    ]) {
        return Some(SandsPresetCategory::Guitars);
    }
    if has_word(&[
        "brass", "trumpet", "horn", "horns", "trombone", "tuba", "fanfare",
    ]) {
        return Some(SandsPresetCategory::Brass);
    }
    if has_word(&[
        "flute",
        "clarinet",
        "oboe",
        "bassoon",
        "sax",
        "saxophone",
        "recorder",
        "panflute",
        "wind",
        "winds",
    ]) {
        return Some(SandsPresetCategory::Winds);
    }
    if has_word(&[
        "violin",
        "viola",
        "cello",
        "contrabass",
        "strings",
        "string",
        "solina",
        "orchestra",
    ]) {
        return Some(SandsPresetCategory::Strings);
    }
    if has_word(&[
        "choir", "vocal", "vocals", "vox", "voice", "formant", "soprano", "tenor",
    ]) {
        return Some(SandsPresetCategory::Vocals);
    }
    if has_word(&["bass", "basses", "bassline", "sub", "reese", "slap"]) {
        return Some(SandsPresetCategory::Basses);
    }
    if has_word(&[
        "pluck",
        "plucks",
        "plucked",
        "harp",
        "koto",
        "pizz",
        "pizzicato",
    ]) {
        return Some(SandsPresetCategory::Plucks);
    }
    if has_word(&["soundscape", "soundscapes"]) {
        return Some(SandsPresetCategory::Soundscapes);
    }
    if has_word(&["atmosphere", "atmospheres", "ambient", "nebula", "cosmos"]) {
        return Some(SandsPresetCategory::Atmospheres);
    }
    if has_word(&["drone", "drones"]) {
        return Some(SandsPresetCategory::Drones);
    }
    if has_word(&["pad", "pads", "lush", "ensemble"]) {
        return Some(SandsPresetCategory::Pads);
    }
    if has_word(&[
        "riser",
        "downlifter",
        "sweep",
        "impact",
        "whoosh",
        "zap",
        "laser",
        "sfx",
        "fx",
    ]) {
        return Some(SandsPresetCategory::FX);
    }
    if has_word(&[
        "perc",
        "percussion",
        "bongo",
        "conga",
        "tom",
        "shaker",
        "drum",
        "kit",
    ]) {
        return Some(SandsPresetCategory::Percussion);
    }
    if has_word(&["rhythm", "rhythms"]) {
        return Some(SandsPresetCategory::Rhythms);
    }
    if has_word(&["arp", "arpeggio", "seq", "sequence", "gate", "gated"]) {
        return Some(SandsPresetCategory::Synths);
    }
    if has_word(&["keys", "key", "chord", "stab"]) {
        return Some(SandsPresetCategory::Keys);
    }
    if has_word(&["lead", "leads", "screamer", "hoover", "supersaw"]) {
        return Some(SandsPresetCategory::Synths);
    }
    None
}

// ============================================================================
// Pure-Rust `#![forbid(unsafe_code)]` FIPS 180-4 SHA-256 Implementation
// ============================================================================

const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone)]
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub const fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn digest(bytes: &[u8]) -> [u8; 32] {
        let mut h = Self::new();
        h.update(bytes);
        h.finalize()
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

pub fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0f) as usize] as char);
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_fips_180_4_vectors() {
        assert_eq!(
            hex_encode(&Sha256::digest(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&Sha256::digest(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode(&Sha256::digest(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn sands_taxonomy_covers_all_24_unified_categories() {
        assert_eq!(ALL_SANDS_CATEGORIES.len(), 24);
        let both = [RegisterRange::Low, RegisterRange::Hi];
        for cat in ALL_SANDS_CATEGORIES {
            assert_eq!(
                cat.desktop_categories(&both),
                vec![cat.as_str().to_string()]
            );
        }
    }

    #[test]
    fn metadata_mapper_handles_serum_prefixes_and_instrument_nouns() {
        assert_eq!(
            match_metadata_to_sands_category("Polysynth", "Serum/BA - Dubstep", "BA Reese 01"),
            Some(SandsPresetCategory::Basses)
        );
        // Authoritative BA prefix wins over Pluck noun in bass plucks
        assert_eq!(
            match_metadata_to_sands_category("", "Bass", "BA Analog Pluck [SN]"),
            Some(SandsPresetCategory::Basses)
        );
        // Specific instrument nouns win over generic SY/KY/PR/PL prefixes, including CamelCase
        assert_eq!(
            match_metadata_to_sands_category("", "Synth", "SY AnalogBrass [SD]"),
            Some(SandsPresetCategory::Brass)
        );
        assert_eq!(
            match_metadata_to_sands_category("", "Misc", "KY punchOrgan [GS]"),
            Some(SandsPresetCategory::Organs)
        );
        assert_eq!(
            match_metadata_to_sands_category("", "Misc", "PR 808 Kick Circuit [SD]"),
            Some(SandsPresetCategory::Eights08s)
        );
        assert_eq!(
            match_metadata_to_sands_category("", "Plucked", "PL Big Bells [AS]"),
            Some(SandsPresetCategory::Bells)
        );
        // u-he Diva hierarchical `Main:Sub` embedded category tags
        assert_eq!(
            match_metadata_to_sands_category(
                "Bass:Analogue, Bass:Plucks",
                "1 BASS",
                "MK Bass In Tube"
            ),
            Some(SandsPresetCategory::Basses)
        );
        assert_eq!(
            match_metadata_to_sands_category("Keys:Organs", "3 POLY SYNTH", "HS Gammond"),
            Some(SandsPresetCategory::Organs)
        );
        assert_eq!(
            match_metadata_to_sands_category("Pads:Strings", "4 DREAM SYNTH", "IW Ensemble"),
            Some(SandsPresetCategory::Strings)
        );
        // u-he BrontoScorpio `BS ` initial doesn't false-match Basses
        assert_eq!(
            match_metadata_to_sands_category("", "4 DREAM SYNTH", "BS Deep Space Diva"),
            Some(SandsPresetCategory::Pads)
        );
        assert_eq!(
            match_metadata_to_sands_category("", "patches_factory/E. Pianos", "Crystal Tines"),
            Some(SandsPresetCategory::Keys)
        );
        assert_eq!(
            match_metadata_to_sands_category("", "OB-Xf", "013 Marimba"),
            Some(SandsPresetCategory::Mallets)
        );
        // Generic "Polysynth" with generic name returns None so acoustic forensics decides!
        assert_eq!(
            match_metadata_to_sands_category("Polysynth", "User Bank", "Patch 042"),
            None
        );
    }

    #[test]
    fn source_preset_sha256_is_invariant_to_category_and_filename() {
        let fxp = b"CcnK\x00\x00\x01\x00FBChserum_patch_payload_bytes";
        let h1 = compute_source_preset_sha256("Xfer Serum.vst3", fxp);
        let h2 = compute_source_preset_sha256("serum", fxp);
        assert_eq!(h1, h2);
        let h_other_synth = compute_source_preset_sha256("Surge XT", fxp);
        assert_ne!(h1, h_other_synth);
    }
}
