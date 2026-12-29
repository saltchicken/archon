//! Pure ZONOS3 Voice Design steering controls and `/v2/generate` payload builder.
//!
//! Mirrors the steering-bundle parameter set (`assets/steering/studio_bundle_mect60k_x10.json`):
//! - Embedding-space (`raw`) sets require `speaker_mode: "embedding"`.
//! - Hidden-space (`attnres_source`) sets work in both `embedding` and `reference` modes.
//! - Bipolar `projection` splits into `delivery.whisper` (< 0) and `delivery.loud` (> 0).
//! - `emphasis` expands to `emphasis_nv_nodur.emphasis` (4x) + `mood.arousal` (1x).
//! - `mandarin` accent sets `mandarin.cmn` (1x) + `mandarin_hidden.cmn` (1/3x).

use anyhow::{Result, bail};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;

/// Steering-bundle sets that live in speaker-embedding (`raw`) space and
/// therefore require `speaker_mode: "embedding"`.
pub(super) const RAW_CONTROL_SETS: &[&str] = &[
    "identity",
    "pitch",
    "texture",
    "room",
    "accents_en",
    "accents_l1",
    "mandarin",
];

/// Built-in presets from `assets/steering/studio_bundle_mect60k_x10.json`.
pub(super) const PRESETS: &[(&str, &[(&str, f64)])] = &[
    (
        "BBC newsreader",
        &[
            ("accents_en.british", 1.5),
            ("texture.authoritative", 3.0),
            ("room.clean", 2.0),
        ],
    ),
    (
        "Elderly Scottish narrator",
        &[
            ("identity.age", 1.5),
            ("accents_en.scottish", 1.5),
            ("texture.deep", 2.0),
            ("pitch.pitch_range", -1.0),
        ],
    ),
    (
        "Young Australian",
        &[
            ("identity.age", -1.5),
            ("accents_en.australian", 1.5),
            ("pitch.pitch_range", 1.0),
        ],
    ),
    (
        "Gravelly old man",
        &[
            ("identity.gender", -1.0),
            ("identity.age", 2.0),
            ("texture.raspy", 3.0),
            ("texture.deep", 2.0),
        ],
    ),
    (
        "Soft-spoken Irish woman",
        &[
            ("identity.gender", 1.0),
            ("accents_en.irish", 1.5),
            ("texture.soft", 3.0),
        ],
    ),
    (
        "Indian English caller",
        &[("accents_en.indian", 1.5), ("room.clean", -2.0)],
    ),
    (
        "Chatty podcaster",
        &[
            ("delivery.conversational", 3.0),
            ("room.clean", 1.0),
            ("expressive.expressive", 4.0),
        ],
    ),
    (
        "Late-night radio",
        &[
            ("texture.deep", 2.0),
            ("room.clean", 3.0),
            ("delivery.tempo", -0.8),
            ("delivery.whisper", 0.6),
        ],
    ),
];

/// Speaker conditioning path for `/v2/generate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum SpeakerMode {
    Embedding,
    Reference,
}

impl SpeakerMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Embedding => "embedding",
            Self::Reference => "reference",
        }
    }
}

/// Streaming decode strategy for `/v2/generate`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub enum StreamDecode {
    Prefix,
    Whole,
}

impl StreamDecode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Prefix => "prefix",
            Self::Whole => "whole",
        }
    }
}

/// Resolved speaker conditioning source for a `/v2/generate` request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum SpeakerSource {
    /// Speaker ID or label (`speaker_embedding_id`).
    VoiceId(String),
    /// Base64-encoded reference audio clip (`speaker_audio_base64`).
    AudioBase64(String),
    /// Base64-encoded `.npy`/`.npz` speaker embedding (`speaker_embedding_base64`).
    EmbeddingBase64(String),
    /// Explicitly omit speaker conditioning fields.
    None,
}

/// Pure parameter bag for building a `/v2/generate` JSON payload.
#[derive(Debug, Clone, Default)]
pub(super) struct GenerateParams {
    pub preset: Option<String>,
    pub accent: Option<String>,
    pub accent_strength: Option<f64>,
    pub accent_adapter: Option<String>,
    pub gender: Option<f64>,
    pub age: Option<f64>,
    pub pitch: Option<f64>,
    pub range: Option<f64>,
    pub deep: Option<f64>,
    pub bright: Option<f64>,
    pub husky: Option<f64>,
    pub raspy: Option<f64>,
    pub soft: Option<f64>,
    pub authority: Option<f64>,
    pub room: Option<f64>,
    pub projection: Option<f64>,
    pub pace: Option<f64>,
    pub chatty: Option<f64>,
    pub hesitant: Option<f64>,
    pub lively: Option<f64>,
    pub emphasis: Option<f64>,
    pub valence: Option<f64>,
    pub arousal: Option<f64>,
    pub angry: Option<f64>,
    pub happy: Option<f64>,
    pub sad: Option<f64>,
    pub calm: Option<f64>,
    pub scared: Option<f64>,
    pub confused: Option<f64>,
    pub controls: BTreeMap<String, f64>,
    pub speaker_mode: Option<SpeakerMode>,
    pub steer_hold: Option<f64>,
    pub steer_onset: Option<f64>,
    pub steer_ramp: Option<f64>,
    pub controls_cfg_scale: Option<f64>,
    pub language: Option<String>,
    pub text_normalization: Option<bool>,
    pub seed: Option<u32>,
    pub temperature: Option<f64>,
    pub speaker_cfg_scale: Option<f64>,
    pub laci: bool,
    pub stream_decode: Option<StreamDecode>,
    pub decoder: Option<String>,
}

pub(super) fn normalize_name(s: &str) -> String {
    s.trim().to_ascii_lowercase()
}

pub(super) fn is_none_sentinel(s: &str) -> bool {
    let n = normalize_name(s);
    n.is_empty() || n == "none"
}

pub(super) fn is_raw_control(key: &str) -> bool {
    key.split_once('.')
        .is_some_and(|(set, _)| RAW_CONTROL_SETS.contains(&set))
}

pub(super) fn ensure_finite(name: &str, value: f64) -> Result<f64> {
    if !value.is_finite() {
        bail!("`{name}` must be a finite number, got {value}");
    }
    Ok(value)
}

pub(super) fn validate_range(name: &str, value: f64, min: f64, max: f64) -> Result<f64> {
    let v = ensure_finite(name, value)?;
    if !(min..=max).contains(&v) {
        bail!("`{name}` must be in [{min}, {max}], got {v}");
    }
    Ok(v)
}

fn set_control(controls: &mut BTreeMap<String, f64>, key: &str, value: f64) -> Result<()> {
    let v = ensure_finite(key, value)?;
    if v == 0.0 {
        controls.remove(key);
    } else {
        controls.insert(key.to_string(), v);
    }
    Ok(())
}

fn clear_accent_controls(controls: &mut BTreeMap<String, f64>) {
    controls.retain(|k, _| {
        !k.starts_with("accents_en.")
            && !k.starts_with("accents_l1.")
            && !k.starts_with("mandarin.")
            && k != "mandarin_hidden.cmn"
    });
}

fn apply_preset(controls: &mut BTreeMap<String, f64>, name: &str) -> Result<()> {
    if is_none_sentinel(name) {
        return Ok(());
    }
    let needle = normalize_name(name);
    let Some((_, entries)) = PRESETS
        .iter()
        .find(|(preset_name, _)| normalize_name(preset_name) == needle)
    else {
        let names: Vec<&str> = PRESETS.iter().map(|(n, _)| *n).collect();
        bail!(
            "Unknown preset {name:?}. Available presets: {}",
            names.join(", ")
        );
    };
    for &(key, val) in *entries {
        set_control(controls, key, val)?;
    }
    Ok(())
}

fn apply_accent(controls: &mut BTreeMap<String, f64>, name: &str, strength: f64) -> Result<()> {
    let strength = ensure_finite("accent_strength", strength)?;
    clear_accent_controls(controls);
    if is_none_sentinel(name) || strength == 0.0 {
        return Ok(());
    }
    match normalize_name(name).as_str() {
        "american" | "north america" | "north_america" | "us" => {
            set_control(controls, "accents_en.american", strength)?;
        }
        "british" | "england" | "uk" => {
            set_control(controls, "accents_en.british", strength)?;
        }
        "scottish" | "scotland" => {
            set_control(controls, "accents_en.scottish", strength)?;
        }
        "irish" | "ireland" => {
            set_control(controls, "accents_en.irish", strength)?;
        }
        "welsh" | "wales" => {
            set_control(controls, "accents_en.welsh", strength)?;
        }
        "australian" | "australia" | "au" => {
            set_control(controls, "accents_en.australian", strength)?;
        }
        "indian" | "india" => {
            set_control(controls, "accents_en.indian", strength)?;
        }
        "hin" | "hindi" => {
            set_control(controls, "accents_l1.hin", strength)?;
        }
        "spa" | "spanish" => {
            set_control(controls, "accents_l1.spa", strength)?;
        }
        "fra" | "french" => {
            set_control(controls, "accents_l1.fra", strength)?;
        }
        "por" | "portuguese" => {
            set_control(controls, "accents_l1.por", strength)?;
        }
        "deu" | "german" => {
            set_control(controls, "accents_l1.deu", strength)?;
        }
        "vie" | "vietnamese" => {
            set_control(controls, "accents_l1.vie", strength)?;
        }
        "pol" | "polish" => {
            set_control(controls, "accents_l1.pol", strength)?;
        }
        "mandarin" | "cmn" | "china" => {
            set_control(controls, "mandarin.cmn", strength)?;
            set_control(controls, "mandarin_hidden.cmn", strength / 3.0)?;
        }
        other => bail!(
            "Unknown steering accent {other:?}. Valid values: american/\"North America\", \
             british/England, scottish/Scotland, irish/Ireland, welsh/Wales, \
             australian/Australia, indian/India, hin/Hindi, spa/Spanish, fra/French, \
             por/Portuguese, deu/German, vie/Vietnamese, pol/Polish, mandarin/cmn, none. \
             (For server LoRA accent adapters use `accent_adapter`.)"
        ),
    }
    Ok(())
}

pub(super) fn build_controls(params: &GenerateParams) -> Result<BTreeMap<String, f64>> {
    let mut controls = BTreeMap::new();

    if let Some(preset) = &params.preset {
        apply_preset(&mut controls, preset)?;
    }

    // Direct 1-to-1 Voice Design sliders.
    let sliders: &[(&str, Option<f64>)] = &[
        ("identity.gender", params.gender),
        ("identity.age", params.age),
        ("pitch.pitch", params.pitch),
        ("pitch.pitch_range", params.range),
        ("texture.deep", params.deep),
        ("texture.shrill", params.bright),
        ("texture.husky", params.husky),
        ("texture.raspy", params.raspy),
        ("texture.soft", params.soft),
        ("texture.authoritative", params.authority),
        ("room.clean", params.room),
        ("delivery.tempo", params.pace),
        ("delivery.conversational", params.chatty),
        ("disfluency.disfluent", params.hesitant),
        ("expressive.expressive", params.lively),
        ("mood.valence", params.valence),
        ("mood.arousal", params.arousal),
        ("emotions.angry", params.angry),
        ("emotions.happy", params.happy),
        ("emotions.sad", params.sad),
        ("emotions.serene", params.calm),
        ("emotions.scared", params.scared),
        ("emotions.confused", params.confused),
    ];
    for &(key, val) in sliders {
        if let Some(v) = val {
            set_control(&mut controls, key, v)?;
        }
    }

    // Bipolar split: projection < 0 -> delivery.whisper, > 0 -> delivery.loud.
    if let Some(proj) = params.projection {
        let proj = ensure_finite("projection", proj)?;
        controls.remove("delivery.whisper");
        controls.remove("delivery.loud");
        if proj < 0.0 {
            set_control(&mut controls, "delivery.whisper", -proj)?;
        } else if proj > 0.0 {
            set_control(&mut controls, "delivery.loud", proj)?;
        }
    }

    // Emphasis expands to emphasis_nv_nodur.emphasis (4x) + mood.arousal (1x).
    if let Some(emp) = params.emphasis {
        let emp = ensure_finite("emphasis", emp)?;
        if emp != 0.0 {
            let next_emp = controls
                .get("emphasis_nv_nodur.emphasis")
                .copied()
                .unwrap_or(0.0)
                + 4.0 * emp;
            let next_arousal = controls.get("mood.arousal").copied().unwrap_or(0.0) + emp;
            set_control(&mut controls, "emphasis_nv_nodur.emphasis", next_emp)?;
            set_control(&mut controls, "mood.arousal", next_arousal)?;
        }
    }

    if let Some(accent) = &params.accent {
        let strength = params.accent_strength.unwrap_or(1.0);
        apply_accent(&mut controls, accent, strength)?;
    }

    // Raw `<set>.<direction>: dose` overrides applied last; dose 0 removes a control.
    for (raw_key, &dose) in &params.controls {
        let key = raw_key.trim();
        if key.is_empty() || !key.contains('.') {
            bail!("Invalid `controls` key {raw_key:?}: expected `<set>.<direction>`");
        }
        set_control(&mut controls, key, dose)?;
    }

    Ok(controls)
}

/// Build the JSON request body for `POST /v2/generate`.
pub(super) fn build_generate_payload(
    text: &str,
    speaker: &SpeakerSource,
    params: &GenerateParams,
) -> Result<Value> {
    if text.trim().is_empty() {
        bail!("`text` must be non-empty for `tts speak`.");
    }

    let mut body = Map::new();
    body.insert("text".into(), Value::String(text.to_string()));
    body.insert("stream".into(), Value::Bool(true));
    body.insert("format".into(), Value::String("pcm".into()));

    match speaker {
        SpeakerSource::VoiceId(id) if !id.is_empty() => {
            body.insert("speaker_embedding_id".into(), Value::String(id.clone()));
        }
        SpeakerSource::AudioBase64(b64) if !b64.is_empty() => {
            body.insert("speaker_audio_base64".into(), Value::String(b64.clone()));
        }
        SpeakerSource::EmbeddingBase64(b64) if !b64.is_empty() => {
            body.insert(
                "speaker_embedding_base64".into(),
                Value::String(b64.clone()),
            );
        }
        _ => {}
    }

    // Steering controls & speaker_mode resolution.
    let controls = build_controls(params)?;
    let raw_keys: Vec<&str> = controls
        .keys()
        .map(String::as_str)
        .filter(|k| is_raw_control(k))
        .collect();

    let effective_mode = match params.speaker_mode {
        Some(SpeakerMode::Reference) if !raw_keys.is_empty() => {
            bail!(
                "Embedding-space control(s) [{}] require `speaker_mode = \"embedding\"`",
                raw_keys.join(", ")
            );
        }
        Some(mode) => Some(mode),
        None if !raw_keys.is_empty() => Some(SpeakerMode::Embedding),
        None => None,
    };

    if let Some(mode) = effective_mode {
        body.insert("speaker_mode".into(), Value::String(mode.as_str().into()));
    }

    if !controls.is_empty() {
        let mut ctrl_obj = Map::new();
        for (k, v) in controls {
            ctrl_obj.insert(k, json!(v));
        }
        body.insert("controls".into(), Value::Object(ctrl_obj));
    }

    // LoRA accent adapter (distinct from steering-bundle `accent`).
    if let Some(adapter) = params
        .accent_adapter
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let strength = ensure_finite("accent_strength", params.accent_strength.unwrap_or(1.0))?;
        body.insert("accent".into(), Value::String(adapter.to_string()));
        body.insert("accent_strength".into(), json!(strength));
    }

    // Steer-then-hold schedule.
    if let Some(hold) = params.steer_hold {
        body.insert(
            "steer_hold".into(),
            json!(validate_range("steer_hold", hold, 0.0, 1.0)?),
        );
    }
    if let Some(onset) = params.steer_onset {
        body.insert(
            "steer_onset_seconds".into(),
            json!(validate_range("steer_onset", onset, 0.0, 600.0)?),
        );
    }
    if let Some(ramp) = params.steer_ramp {
        body.insert(
            "steer_ramp_seconds".into(),
            json!(validate_range("steer_ramp", ramp, 0.0, 600.0)?),
        );
    }
    if let Some(cfg) = params.controls_cfg_scale {
        body.insert(
            "controls_cfg_scale".into(),
            json!(ensure_finite("controls_cfg_scale", cfg)?),
        );
    }

    // Generation options.
    if let Some(lang) = params
        .language
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        body.insert("language".into(), Value::String(lang.to_string()));
    }
    if let Some(false) = params.text_normalization {
        body.insert("text_normalization".into(), Value::Bool(false));
    }
    if let Some(seed) = params.seed {
        body.insert("seed".into(), json!(seed));
    }
    if let Some(temp) = params.temperature {
        body.insert(
            "temperature".into(),
            json!(ensure_finite("temperature", temp)?),
        );
    }
    if let Some(cfg) = params.speaker_cfg_scale {
        let v = ensure_finite("speaker_cfg_scale", cfg)?;
        if v < 0.0 {
            bail!("`speaker_cfg_scale` must be >= 0, got {v}");
        }
        body.insert("speaker_cfg_scale".into(), json!(v));
    }
    if params.laci {
        body.insert("laci".into(), Value::Bool(true));
    }
    if let Some(sd) = params.stream_decode {
        body.insert("stream_decode".into(), Value::String(sd.as_str().into()));
    }
    if let Some(decoder) = params
        .decoder
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        body.insert("decoder".into(), Value::String(decoder.to_string()));
    }

    Ok(Value::Object(body))
}

/// Format built-in Voice Design presets as a readable table.
pub(super) fn format_presets() -> String {
    PRESETS
        .iter()
        .map(|(name, entries)| {
            let pairs: Vec<String> = entries.iter().map(|(k, v)| format!("{k}={v}")).collect();
            format!("- {name}: {}", pairs.join(", "))
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    fn glow() -> SpeakerSource {
        SpeakerSource::VoiceId("glow".into())
    }

    #[test]
    fn default_v2_request_uses_glow() {
        let body = build_generate_payload("hello", &glow(), &GenerateParams::default()).unwrap();
        assert_eq!(
            body,
            json!({
                "text": "hello",
                "stream": true,
                "format": "pcm",
                "speaker_embedding_id": "glow",
            })
        );
    }

    #[test]
    fn voice_design_accent_and_steer_hold_request() {
        let params = GenerateParams {
            accent: Some("Australia".into()),
            accent_strength: Some(1.0),
            steer_hold: Some(0.35),
            ..GenerateParams::default()
        };
        let body = build_generate_payload("Hello", &glow(), &params).unwrap();
        assert_eq!(
            body,
            json!({
                "text": "Hello",
                "stream": true,
                "format": "pcm",
                "speaker_embedding_id": "glow",
                "speaker_mode": "embedding",
                "controls": {
                    "accents_en.australian": 1.0,
                },
                "steer_hold": 0.35,
            })
        );
    }

    #[test]
    fn preset_late_night_radio_maps_whisper_and_sets_embedding_mode() {
        let params = GenerateParams {
            preset: Some("late-night radio".into()),
            ..GenerateParams::default()
        };
        let body = build_generate_payload("Good evening.", &glow(), &params).unwrap();
        assert_eq!(body["speaker_mode"], "embedding");
        assert_eq!(
            body["controls"],
            json!({
                "delivery.tempo": -0.8,
                "delivery.whisper": 0.6,
                "room.clean": 3.0,
                "texture.deep": 2.0,
            })
        );
    }

    #[test]
    fn explicit_sliders_and_raw_controls_override_preset() {
        let mut raw = BTreeMap::new();
        raw.insert("pitch.pitch_range".into(), 0.0);
        raw.insert("mood.valence".into(), 2.5);
        let params = GenerateParams {
            preset: Some("Young Australian".into()),
            age: Some(0.0),
            accent: Some("none".into()),
            controls: raw,
            ..GenerateParams::default()
        };
        let body = build_generate_payload("Test", &glow(), &params).unwrap();
        assert!(body.get("speaker_mode").is_none());
        assert_eq!(
            body["controls"],
            json!({
                "mood.valence": 2.5,
            })
        );
    }

    #[test]
    fn hidden_only_controls_do_not_force_embedding_mode() {
        let params = GenerateParams {
            happy: Some(3.0),
            projection: Some(1.5),
            calm: Some(2.0),
            ..GenerateParams::default()
        };
        let body = build_generate_payload("Yay", &glow(), &params).unwrap();
        assert!(body.get("speaker_mode").is_none());
        assert_eq!(
            body["controls"],
            json!({
                "delivery.loud": 1.5,
                "emotions.happy": 3.0,
                "emotions.serene": 2.0,
            })
        );
    }

    #[test]
    fn negative_projection_maps_to_whisper() {
        let params = GenerateParams {
            projection: Some(-1.2),
            ..GenerateParams::default()
        };
        let body = build_generate_payload("Shh", &glow(), &params).unwrap();
        assert_eq!(body["controls"], json!({ "delivery.whisper": 1.2 }));
    }

    #[test]
    fn mandarin_sets_raw_and_hidden_directions() {
        let params = GenerateParams {
            accent: Some("mandarin".into()),
            accent_strength: Some(1.5),
            ..GenerateParams::default()
        };
        let body = build_generate_payload("Hi", &glow(), &params).unwrap();
        assert_eq!(body["speaker_mode"], "embedding");
        assert_eq!(
            body["controls"],
            json!({
                "mandarin.cmn": 1.5,
                "mandarin_hidden.cmn": 0.5,
            })
        );
    }

    #[test]
    fn emphasis_accumulates_into_arousal() {
        let params = GenerateParams {
            arousal: Some(1.0),
            emphasis: Some(1.5),
            ..GenerateParams::default()
        };
        let body = build_generate_payload("Now!", &glow(), &params).unwrap();
        assert_eq!(
            body["controls"],
            json!({
                "emphasis_nv_nodur.emphasis": 6.0,
                "mood.arousal": 2.5,
            })
        );
    }

    #[test]
    fn reference_mode_rejects_raw_controls() {
        let params = GenerateParams {
            speaker_mode: Some(SpeakerMode::Reference),
            gender: Some(1.0),
            ..GenerateParams::default()
        };
        let err = build_generate_payload("Hi", &glow(), &params).unwrap_err();
        assert!(err.to_string().contains("Embedding-space"));
    }

    #[test]
    fn steer_hold_range_is_validated() {
        let params = GenerateParams {
            steer_hold: Some(1.5),
            ..GenerateParams::default()
        };
        assert!(build_generate_payload("Hi", &glow(), &params).is_err());
    }

    #[test]
    fn none_speaker_omits_speaker_field() {
        let body =
            build_generate_payload("Hi", &SpeakerSource::None, &GenerateParams::default()).unwrap();
        assert!(body.get("speaker_embedding_id").is_none());
        assert!(body.get("speaker_audio_base64").is_none());
        assert!(body.get("speaker_embedding_base64").is_none());
    }

    #[test]
    fn rejects_blank_text_and_invalid_control_keys() {
        assert!(build_generate_payload("   ", &glow(), &GenerateParams::default()).is_err());

        let mut bad = BTreeMap::new();
        bad.insert("no_dot".into(), 1.0);
        let params = GenerateParams {
            controls: bad,
            ..GenerateParams::default()
        };
        assert!(build_generate_payload("Hi", &glow(), &params).is_err());
    }

    #[test]
    fn rejects_non_finite_values() {
        let params = GenerateParams {
            temperature: Some(f64::NAN),
            ..GenerateParams::default()
        };
        assert!(build_generate_payload("Hi", &glow(), &params).is_err());
    }

    #[test]
    fn format_presets_includes_known_entries() {
        let listing = format_presets();
        assert!(listing.contains("BBC newsreader"));
        assert!(listing.contains("Late-night radio"));
        assert!(listing.contains("accents_en.british=1.5"));
    }
}
