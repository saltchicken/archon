//! Serde helpers for tolerating LLM output where:
//! - A `Vec<String>` field is sometimes sent as a single string (e.g. `"*.rs"`) instead of an array.
//! - A numeric field (`u64`, `usize`, `u32`, `i64`) is sometimes sent as a numeric string (e.g. `"8"` instead of `8`).
//! - A `Vec<T>` object-list field is sometimes sent as a single object, a JSON-encoded string of an array/object, or an array containing JSON-encoded object strings.

use serde::Deserialize as _;

/// Deserializes a JSON value into `Vec<String>`, accepting `null` (as empty),
/// a single string (`"*.rs"`), or an array of strings (`["*.rs", "src/**/*.toml"]`).
///
/// This is used on tool-args fields that LLMs sometimes "flatten" from
/// a single-element array into a bare string or explicitly send as `null`.
pub fn deserialize_string_list<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct StringListVisitor;

    impl<'v> serde::de::Visitor<'v> for StringListVisitor {
        type Value = Vec<String>;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("null, a string, or an array of strings")
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(Vec::new())
        }

        fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(vec![v.to_string()])
        }

        fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(vec![v])
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'v>,
        {
            let mut items = Vec::new();
            while let Some(item) = serde::de::SeqAccess::next_element::<String>(&mut seq)? {
                items.push(item);
            }
            Ok(items)
        }
    }

    deserializer.deserialize_any(StringListVisitor)
}

/// Deserializes a JSON value into `Option<Vec<String>>`, accepting
/// `null`, a single string, or an array of strings.
pub fn deserialize_optional_string_list<'de, D>(
    deserializer: D,
) -> Result<Option<Vec<String>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct OptStringListVisitor;

    impl<'v> serde::de::Visitor<'v> for OptStringListVisitor {
        type Value = Option<Vec<String>>;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("null, a string, or an array of strings")
        }

        fn visit_unit<E>(self) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(None)
        }

        fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(Some(vec![v.to_string()]))
        }

        fn visit_string<E>(self, v: String) -> Result<Self::Value, E>
        where
            E: serde::de::Error,
        {
            Ok(Some(vec![v]))
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'v>,
        {
            let mut items = Vec::new();
            while let Some(item) = serde::de::SeqAccess::next_element::<String>(&mut seq)? {
                items.push(item);
            }
            Ok(Some(items))
        }
    }

    deserializer.deserialize_any(OptStringListVisitor)
}

// ── Object-list deserializers (LLM tolerance) ────────────────────────────────

fn parse_object_or_list_value<T>(
    value: serde_json::Value,
    idx_ctx: Option<usize>,
) -> Result<Vec<T>, String>
where
    T: serde::de::DeserializeOwned,
{
    let prefix = match idx_ctx {
        Some(i) => format!("element [{i}]: "),
        None => String::new(),
    };

    match value {
        serde_json::Value::Null => Ok(Vec::new()),
        serde_json::Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for (i, item) in items.into_iter().enumerate() {
                let mut parsed = parse_object_or_list_value::<T>(item, Some(idx_ctx.unwrap_or(i)))?;
                out.append(&mut parsed);
            }
            Ok(out)
        }
        serde_json::Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.starts_with('[')
                && let Ok(arr) = serde_json::from_str::<serde_json::Value>(trimmed)
                && arr.is_array()
            {
                return parse_object_or_list_value::<T>(arr, idx_ctx);
            }
            serde_json::from_str::<T>(trimmed)
                .map(|item| vec![item])
                .map_err(|e| {
                    format!(
                        "{prefix}expected a JSON object (not a stringified blob), and failed to parse string as JSON object: {e}"
                    )
                })
        }
        other => serde_json::from_value::<T>(other)
            .map(|item| vec![item])
            .map_err(|e| format!("{prefix}{e}")),
    }
}

/// Deserializes a JSON value into `Vec<T>`, tolerating common LLM serialization
/// quirks:
/// - `[ {...}, {...} ]` (standard array of objects)
/// - `"[ {...}, {...} ]"` (entire array double-serialized as a JSON string)
/// - `[ {...}, "{...}" ]` or `[ {...}, "[{...}]" ]` (individual elements double-serialized)
/// - `{...}` or `"{...}"` (single object passed without a surrounding array)
/// - `null` (treated as an empty `Vec`)
pub fn deserialize_object_or_list<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    let raw = serde_json::Value::deserialize(deserializer)?;
    parse_object_or_list_value::<T>(raw, None).map_err(serde::de::Error::custom)
}

// ── Numeric deserializers (LLM tolerance) ─────────────────────────────────────
// LLMs sometimes emit numeric JSON values as strings (e.g. `"8"` instead of `8`),
// and large integers (> 2^53) can arrive as scientific-notation strings
// (e.g. `"9.876543210987654e+15"`) after an f64 round-trip. These helpers accept
// a JSON number, a plain numeric string, or a whole non-negative float/sci-notation
// string.

macro_rules! impl_opt_numeric {
    ($name:ident, $ty:ty, $ty_name:expr) => {
        /// Deserializes a JSON value into `Option<$ty>`, accepting `null`,
        /// a JSON number, or a numeric string (e.g. `"42"`, `"9.8765e15"`).
        pub fn $name<'de, D>(deserializer: D) -> Result<Option<$ty>, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            let v = Option::<serde_json::Value>::deserialize(deserializer)?;
            match v {
                None => Ok(None),
                Some(serde_json::Value::Number(n)) => {
                    // Prefer the unsigned path so the full u64 range is accepted,
                    // then fall back to i64 for signed targets / negative values.
                    let parsed = n
                        .as_u64()
                        .and_then(|u| <$ty>::try_from(u).ok())
                        .or_else(|| n.as_i64().and_then(|i| <$ty>::try_from(i).ok()));
                    parsed.map(Some).ok_or_else(|| {
                        serde::de::Error::invalid_value(
                            serde::de::Unexpected::Other("number"),
                            &$ty_name,
                        )
                    })
                }
                Some(serde_json::Value::String(s)) => {
                    let t = s.trim();
                    // 1) plain integer literal (e.g. "42"); 2) float / scientific
                    //    notation (e.g. "9.876543210987654e+15") — accept only whole,
                    //    non-negative values so no precision is silently lost.
                    let parsed = t.parse::<$ty>().ok().or_else(|| {
                        t.parse::<f64>()
                            .ok()
                            .filter(|f| f.is_finite() && *f >= 0.0 && f.fract() == 0.0)
                            .and_then(|f| <$ty>::try_from(f as u64).ok())
                    });
                    parsed.map(Some).ok_or_else(|| {
                        serde::de::Error::invalid_value(serde::de::Unexpected::Str(&s), &$ty_name)
                    })
                }
                Some(_) => Err(serde::de::Error::invalid_type(
                    serde::de::Unexpected::Other("value"),
                    &$ty_name,
                )),
            }
        }
    };
}

impl_opt_numeric!(opt_u64, u64, "u64");
impl_opt_numeric!(opt_usize, usize, "usize");
impl_opt_numeric!(opt_u32, u32, "u32");
impl_opt_numeric!(opt_u16, u16, "u16");
impl_opt_numeric!(opt_i64, i64, "i64");

/// Deserializes a JSON value into `Option<f64>`, accepting `null`, a JSON
/// number (integer or float), or a numeric string (e.g. `"0.8"`, `"1"`,
/// `"9.8765e15"`).
///
/// Unlike the integer helpers above, fractional values are valid here — this is
/// used for float params like `cfg`, `denoise`, and LoRA `strength`, which LLMs
/// sometimes emit as strings (e.g. `"1"` instead of `1`). Non-numeric strings
/// and other JSON types are rejected.
pub fn opt_f64<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Option::<serde_json::Value>::deserialize(deserializer)?;
    match v {
        None => Ok(None),
        Some(serde_json::Value::Number(n)) => n.as_f64().map(Some).ok_or_else(|| {
            serde::de::Error::invalid_value(serde::de::Unexpected::Other("number"), &"f64")
        }),
        Some(serde_json::Value::String(s)) => {
            s.trim().parse::<f64>().ok().map(Some).ok_or_else(|| {
                serde::de::Error::invalid_value(serde::de::Unexpected::Str(&s), &"f64")
            })
        }
        Some(_) => Err(serde::de::Error::invalid_type(
            serde::de::Unexpected::Other("value"),
            &"f64",
        )),
    }
}

/// Deserializes a JSON value into `bool`, accepting `null` (as `false`),
/// a JSON boolean (`true` / `false`), or a string (`"true"`, `"false"`,
/// `"1"`, `"0"`). LLMs sometimes emit booleans as strings.
pub fn lenient_bool<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = Option::<serde_json::Value>::deserialize(deserializer)?;
    match v {
        None => Ok(false),
        Some(serde_json::Value::Bool(b)) => Ok(b),
        Some(serde_json::Value::String(s)) => match s.trim().to_lowercase().as_str() {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            other => Err(serde::de::Error::invalid_value(
                serde::de::Unexpected::Str(other),
                &"bool (true/false)",
            )),
        },
        Some(_) => Err(serde::de::Error::invalid_type(
            serde::de::Unexpected::Other("value"),
            &"bool",
        )),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    // ── Numeric deserializer tests ─────────────────────────────────────────────

    #[derive(serde::Deserialize)]
    struct NumArgs {
        #[serde(default, deserialize_with = "opt_u64")]
        a: Option<u64>,
        #[serde(default, deserialize_with = "opt_usize")]
        b: Option<usize>,
        #[serde(default, deserialize_with = "opt_u32")]
        c: Option<u32>,
        #[serde(default, deserialize_with = "opt_u16")]
        e: Option<u16>,
        #[serde(default, deserialize_with = "opt_i64")]
        d: Option<i64>,
    }

    #[test]
    fn numeric_accepts_json_number() {
        let args: NumArgs = serde_json::from_value(serde_json::json!({
            "a": 42, "b": 10, "c": 7, "e": 8080, "d": -3
        }))
        .unwrap();
        assert_eq!(args.a, Some(42));
        assert_eq!(args.b, Some(10));
        assert_eq!(args.c, Some(7));
        assert_eq!(args.e, Some(8080));
        assert_eq!(args.d, Some(-3));
    }

    #[test]
    fn numeric_accepts_numeric_string() {
        let args: NumArgs = serde_json::from_value(serde_json::json!({
            "a": "42", "b": "10", "c": "7", "e": "8080", "d": "-3"
        }))
        .unwrap();
        assert_eq!(args.a, Some(42));
        assert_eq!(args.b, Some(10));
        assert_eq!(args.c, Some(7));
        assert_eq!(args.e, Some(8080));
        assert_eq!(args.d, Some(-3));
    }

    #[test]
    fn numeric_accepts_null_and_missing() {
        let args: NumArgs = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(args.a, None);
        assert_eq!(args.b, None);
        assert_eq!(args.c, None);
        assert_eq!(args.d, None);

        let args: NumArgs = serde_json::from_value(serde_json::json!({
            "a": null, "b": null, "c": null, "d": null
        }))
        .unwrap();
        assert_eq!(args.a, None);
        assert_eq!(args.b, None);
        assert_eq!(args.c, None);
        assert_eq!(args.d, None);
    }

    #[test]
    fn numeric_rejects_non_numeric_string() {
        let result: Result<NumArgs, _> =
            serde_json::from_value(serde_json::json!({ "a": "hello" }));
        assert!(result.is_err());
    }

    #[test]
    fn numeric_accepts_scientific_notation_string() {
        // Large seeds (> 2^53) can arrive as sci-notation strings after an f64 round-trip.
        let args: NumArgs = serde_json::from_value(serde_json::json!({
            "a": "9.876543210987654e+15"
        }))
        .unwrap();
        assert_eq!(args.a, Some(9876543210987654));
    }

    #[test]
    fn numeric_accepts_u64_beyond_i64_max() {
        // Values in (i64::MAX, u64::MAX] must be accepted for unsigned targets.
        let big: u64 = 17_000_000_000_000_000_000;
        let args: NumArgs = serde_json::from_value(serde_json::json!({ "a": big })).unwrap();
        assert_eq!(args.a, Some(big));
    }

    #[test]
    fn numeric_rejects_non_whole_float_string() {
        // Fractional values are not valid integer seeds — must be rejected.
        let result: Result<NumArgs, _> = serde_json::from_value(serde_json::json!({ "a": "42.5" }));
        assert!(result.is_err());
    }

    // ── f64 deserializer tests ────────────────────────────────────────────────

    #[derive(serde::Deserialize)]
    struct FloatArgs {
        #[serde(default, deserialize_with = "opt_f64")]
        cfg: Option<f64>,
        #[serde(default, deserialize_with = "opt_f64")]
        denoise: Option<f64>,
    }

    #[test]
    fn opt_f64_accepts_json_number() {
        let args: FloatArgs = serde_json::from_value(serde_json::json!({
            "cfg": 1, "denoise": 0.75
        }))
        .unwrap();
        assert_eq!(args.cfg, Some(1.0));
        assert_eq!(args.denoise, Some(0.75));
    }

    #[test]
    fn opt_f64_accepts_numeric_string() {
        let args: FloatArgs = serde_json::from_value(serde_json::json!({
            "cfg": "1", "denoise": "0.8"
        }))
        .unwrap();
        assert_eq!(args.cfg, Some(1.0));
        assert_eq!(args.denoise, Some(0.8));
    }

    #[test]
    fn opt_f64_accepts_scientific_notation_string() {
        let args: FloatArgs = serde_json::from_value(serde_json::json!({
            "cfg": "9.8765e15"
        }))
        .unwrap();
        assert_eq!(args.cfg, Some(9.8765e15));
    }

    #[test]
    fn opt_f64_accepts_null_and_missing() {
        let args: FloatArgs = serde_json::from_value(serde_json::json!({})).unwrap();
        assert_eq!(args.cfg, None);
        assert_eq!(args.denoise, None);

        let args: FloatArgs = serde_json::from_value(serde_json::json!({
            "cfg": null, "denoise": null
        }))
        .unwrap();
        assert_eq!(args.cfg, None);
        assert_eq!(args.denoise, None);
    }

    #[test]
    fn opt_f64_rejects_non_numeric_string_and_bool() {
        let r1: Result<FloatArgs, _> =
            serde_json::from_value(serde_json::json!({ "cfg": "hello" }));
        assert!(r1.is_err());
        let r2: Result<FloatArgs, _> = serde_json::from_value(serde_json::json!({ "cfg": true }));
        assert!(r2.is_err());
    }

    // ── Lenient bool deserializer tests ─────────────────────────────────────

    #[derive(serde::Deserialize)]
    struct BoolArgs {
        #[serde(default, deserialize_with = "lenient_bool")]
        flag: bool,
    }

    #[test]
    fn lenient_bool_accepts_json_boolean() {
        let a: BoolArgs = serde_json::from_value(serde_json::json!({ "flag": true })).unwrap();
        assert!(a.flag);
        let b: BoolArgs = serde_json::from_value(serde_json::json!({ "flag": false })).unwrap();
        assert!(!b.flag);
    }

    #[test]
    fn lenient_bool_accepts_string() {
        let a: BoolArgs = serde_json::from_value(serde_json::json!({ "flag": "true" })).unwrap();
        assert!(a.flag);
        let b: BoolArgs = serde_json::from_value(serde_json::json!({ "flag": "false" })).unwrap();
        assert!(!b.flag);
        let c: BoolArgs = serde_json::from_value(serde_json::json!({ "flag": "1" })).unwrap();
        assert!(c.flag);
    }

    #[test]
    fn lenient_bool_defaults_false_on_null_or_missing() {
        let a: BoolArgs = serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(!a.flag);
        let b: BoolArgs = serde_json::from_value(serde_json::json!({ "flag": null })).unwrap();
        assert!(!b.flag);
    }

    #[test]
    fn lenient_bool_rejects_invalid_string() {
        let r: Result<BoolArgs, _> = serde_json::from_value(serde_json::json!({ "flag": "maybe" }));
        assert!(r.is_err());
    }

    // Integration: verify the deserializers work on real struct fields via
    // `#[serde(deserialize_with)]`.
    #[derive(serde::Deserialize)]
    struct TestArgs {
        #[serde(default, deserialize_with = "deserialize_string_list")]
        include: Vec<String>,
        #[serde(default, deserialize_with = "deserialize_optional_string_list")]
        extends: Option<Vec<String>>,
    }

    #[test]
    fn struct_fields_accept_single_string() {
        let args: TestArgs = serde_json::from_value(serde_json::json!({
            "include": "*.rs",
            "extends": "base"
        }))
        .unwrap();
        assert_eq!(args.include, vec!["*.rs".to_string()]);
        assert_eq!(args.extends, Some(vec!["base".to_string()]));
    }

    #[test]
    fn struct_fields_accept_array() {
        let args: TestArgs = serde_json::from_value(serde_json::json!({
            "include": ["*.rs", "*.toml"],
            "extends": ["a", "b"]
        }))
        .unwrap();
        assert_eq!(args.include, vec!["*.rs".to_string(), "*.toml".to_string()]);
        assert_eq!(args.extends, Some(vec!["a".to_string(), "b".to_string()]));
    }

    #[test]
    fn struct_fields_missing_defaults() {
        let args: TestArgs = serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(args.include.is_empty());
        assert!(args.extends.is_none());
    }

    #[test]
    fn struct_fields_rejects_number() {
        let result: Result<TestArgs, _> =
            serde_json::from_value(serde_json::json!({ "include": 42 }));
        assert!(result.is_err());
    }

    #[derive(serde::Deserialize, Debug, PartialEq)]
    struct DummyHunk {
        s: String,
    }

    #[derive(serde::Deserialize)]
    struct DummyEdits {
        #[serde(default, deserialize_with = "deserialize_object_or_list")]
        edits: Vec<DummyHunk>,
    }

    #[test]
    fn object_or_list_handles_stringified_array_elements_and_single_object() {
        // Whole array stringified
        let a: DummyEdits = serde_json::from_value(serde_json::json!({
            "edits": "[{\"s\": \"one\"}, {\"s\": \"two\"}]"
        }))
        .unwrap();
        assert_eq!(
            a.edits,
            vec![DummyHunk { s: "one".into() }, DummyHunk { s: "two".into() }]
        );

        // Element stringified + nested array stringified
        let b: DummyEdits = serde_json::from_value(serde_json::json!({
            "edits": [{"s": "one"}, "{\"s\": \"two\"}", "[{\"s\": \"three\"}]"]
        }))
        .unwrap();
        assert_eq!(b.edits.len(), 3);
        assert_eq!(b.edits[2].s, "three");

        // Single bare object
        let c: DummyEdits = serde_json::from_value(serde_json::json!({
            "edits": {"s": "solo"}
        }))
        .unwrap();
        assert_eq!(c.edits, vec![DummyHunk { s: "solo".into() }]);
    }
}
