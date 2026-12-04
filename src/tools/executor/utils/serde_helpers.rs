//! Serde helpers for tolerating LLM output where:
//! - A `Vec<String>` field is sometimes sent as a single string (e.g. `"*.rs"`) instead of an array.
//! - A numeric field (`u64`, `usize`, `u32`, `i64`) is sometimes sent as a numeric string (e.g. `"8"` instead of `8`).
//! - An array element that should be a structured object is sometimes double-serialized as a JSON string.
use serde::Deserialize as _;

/// Deserializes a JSON value into `Vec<String>`, accepting either
/// a single string (`"*.rs"`) or an array of strings (`["*.rs", "src/**/*.toml"]`).
///
/// This is used on tool-args fields that LLMs sometimes "flatten" from
/// a single-element array into a bare string.
pub fn deserialize_string_list<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct StringListVisitor;

    impl<'v> serde::de::Visitor<'v> for StringListVisitor {
        type Value = Vec<String>;

        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            f.write_str("a string or an array of strings")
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
// LLMs sometimes double-serialize an array element as a JSON string instead of
// embedding the object directly (e.g. `"[{\"op\": ...}]"` instead of `{"op": ...}`).
// This helper auto-coerces such elements and gives targeted error messages.

/// Deserializes a JSON value into `Vec<T>`, tolerating elements that were
/// accidentally double-serialized as JSON strings (e.g. `"{\"name\": \"a\"}"` instead
/// of `{"name": "a"}`). This handles the common LLM mistake of stringifying an
/// array element that should be a structured object.
///
/// If a string element cannot be parsed into `T`, the error message includes
/// the 0-based index of the offending element to aid diagnosis.
pub fn deserialize_json_object_list<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    let values = Vec::<serde_json::Value>::deserialize(deserializer)?;
    let mut result = Vec::with_capacity(values.len());
    for (i, v) in values.into_iter().enumerate() {
        match v {
            serde_json::Value::String(s) => {
                // Element was serialized as a string — try to parse it as JSON.
                match serde_json::from_str::<T>(&s) {
                    Ok(parsed) => result.push(parsed),
                    Err(e) => {
                        return Err(serde::de::Error::custom(format!(
                            "element [{}]: expected a JSON object, got a string. \
                             If this was meant to be a structured object, make sure it is \
                             not double-serialized as a JSON-encoded string (use an object \
                             literal instead). Parse error: {e}",
                            i
                        )))
                    }
                }
            }
            other => {
                let parsed = serde_json::from_value::<T>(other).map_err(|e| {
                    serde::de::Error::custom(format!("element [{}]: {e}", i))
                })?;
                result.push(parsed);
            }
        }
    }

    Ok(result)
}

// ── Numeric deserializers (LLM tolerance) ─────────────────────────────────────
// LLMs sometimes emit numeric JSON values as strings (e.g. `"8"` instead of `8`).
// These helpers accept both a JSON number and a numeric string.

macro_rules! impl_opt_numeric {
    ($name:ident, $ty:ty, $ty_name:expr) => {
        /// Deserializes a JSON value into `Option<$ty>`, accepting `null`,
        /// a JSON number, or a numeric string (e.g. `"42"`).
        pub fn $name<'de, D>(deserializer: D) -> Result<Option<$ty>, D::Error>
        where
            D: serde::Deserializer<'de>,
        {
            let v = Option::<serde_json::Value>::deserialize(deserializer)?;
            match v {
                None => Ok(None),
                Some(serde_json::Value::Number(n)) => n
                    .as_i64()
                    .and_then(|i| <$ty>::try_from(i).ok())
                    .map(Some)
                    .ok_or_else(|| {
                        serde::de::Error::invalid_value(
                            serde::de::Unexpected::Other("number"),
                            &$ty_name,
                        )
                    }),
                Some(serde_json::Value::String(s)) => {
                    s.trim().parse::<$ty>().map(Some).map_err(|_| {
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

#[cfg(test)]
mod tests {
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
        #[serde(default, deserialize_with = "opt_i64")]
        d: Option<i64>,
    }

    #[test]
    fn numeric_accepts_json_number() {
        let args: NumArgs = serde_json::from_value(serde_json::json!({
            "a": 42, "b": 10, "c": 7, "d": -3
        }))
        .unwrap();
        assert_eq!(args.a, Some(42));
        assert_eq!(args.b, Some(10));
        assert_eq!(args.c, Some(7));
        assert_eq!(args.d, Some(-3));
    }

    #[test]
    fn numeric_accepts_numeric_string() {
        let args: NumArgs = serde_json::from_value(serde_json::json!({
            "a": "42", "b": "10", "c": "7", "d": "-3"
        }))
        .unwrap();
        assert_eq!(args.a, Some(42));
        assert_eq!(args.b, Some(10));
        assert_eq!(args.c, Some(7));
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

    // ── JSON object list deserializer tests ───────────────────────────────────────

    #[derive(serde::Deserialize, PartialEq, Debug)]
    struct ObjItem {
        name: String,
    }

    #[derive(serde::Deserialize, Debug)]
    struct ObjListArgs {
        #[serde(deserialize_with = "deserialize_json_object_list")]
        items: Vec<ObjItem>,
    }

    #[test]
    fn json_object_list_accepts_proper_objects() {
        let args: ObjListArgs = serde_json::from_value(serde_json::json!({
            "items": [{"name": "a"}, {"name": "b"}]
        }))
        .unwrap();
        assert_eq!(args.items.len(), 2);
        assert_eq!(args.items[0].name, "a");
        assert_eq!(args.items[1].name, "b");
    }

    #[test]
    fn json_object_list_coerces_stringified_objects() {
        let args: ObjListArgs = serde_json::from_value(serde_json::json!({
            "items": [{"name": "a"}, "{\"name\": \"b\"}"]
        }))
        .unwrap();
        assert_eq!(args.items.len(), 2);
        assert_eq!(args.items[0].name, "a");
        assert_eq!(args.items[1].name, "b");
    }

    #[test]
    fn json_object_list_rejects_unparseable_string() {
        let result: Result<ObjListArgs, _> = serde_json::from_value(serde_json::json!({
            "items": [{"name": "a"}, "not valid json"]
        }));
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("element [1]"), "error should mention index: {err}");
    }

    #[test]
    fn json_object_list_rejects_wrong_shape() {
        let result: Result<ObjListArgs, _> = serde_json::from_value(serde_json::json!({
            "items": [{"name": "a"}, {"wrong_field": true}]
        }));
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("element [1]"), "error should mention index: {err}");
    }
}
