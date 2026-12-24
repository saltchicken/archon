//! Schema-driven LLM argument coercion.
//!
//! LLMs frequently emit tool-call arguments with minor JSON type mismatches:
//! booleans as strings (`"true"`), numbers or scientific notation as strings
//! (`"8"`, `"9.876543210987654e+15"`), whole-number floats for integers (`5.0`),
//! a single value where an array is expected, double-serialized JSON strings for
//! objects or arrays, or explicit `null` for optional `#[serde(default)]` fields.
//!
//! Rather than annotating dozens of struct fields with custom serde helpers,
//! [`parse_args`] coerces the incoming JSON value against the target type's
//! declared `JsonSchema` (cached per `TypeId`, with `$defs`/`$ref` and
//! `anyOf`/`oneOf` resolution) before handing it to `serde_json::from_value`.
//!
//! Coercion is conservative: it only rewrites values whose declared schema type
//! differs from their actual JSON type, and leaves unconstrained (`"any"`) and
//! unparseable values untouched so `serde` still reports clear errors for
//! genuinely invalid input.

use crate::schema_utils;
use anyhow::{Context, Result};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use std::{
    any::TypeId,
    collections::HashMap,
    sync::{Arc, OnceLock, RwLock},
};

const MAX_DEPTH: usize = 16;

struct CachedSchema {
    root: Value,
    defs: Map<String, Value>,
}

fn cached_schema<T: JsonSchema + 'static>() -> Arc<CachedSchema> {
    static CACHE: OnceLock<RwLock<HashMap<TypeId, Arc<CachedSchema>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    let tid = TypeId::of::<T>();

    if let Ok(guard) = cache.read()
        && let Some(entry) = guard.get(&tid)
    {
        return Arc::clone(entry);
    }

    let root = serde_json::to_value(schemars::schema_for!(T)).unwrap_or(Value::Null);
    let defs = schema_utils::extract_root_defs(&root);
    let entry = Arc::new(CachedSchema { root, defs });

    if let Ok(mut guard) = cache.write() {
        return Arc::clone(guard.entry(tid).or_insert_with(|| Arc::clone(&entry)));
    }
    entry
}

/// Coerce `value` against `T`'s cached JSON Schema without deserializing.
pub(crate) fn coerce_for<T: JsonSchema + 'static>(value: Value) -> Value {
    let cached = cached_schema::<T>();
    coerce_to_schema_with_defs(value, &cached.root, &cached.defs)
}

/// Coerce `json_args` against `T`'s JSON Schema and deserialize into `T`.
pub(crate) fn parse_args<T: DeserializeOwned + JsonSchema + 'static>(
    json_args: &Value,
    tool_name: &str,
) -> Result<T> {
    let cached = cached_schema::<T>();
    let coerced = coerce_to_schema_with_defs(json_args.clone(), &cached.root, &cached.defs);
    serde_json::from_value(coerced)
        .with_context(|| format!("Invalid arguments provided to {tool_name}"))
}

/// Coerce `value` against a standalone JSON Schema (extracting any root `$defs`).
#[cfg(test)]
fn coerce_to_schema(value: Value, schema: &Value) -> Value {
    let defs = schema_utils::extract_root_defs(schema);
    coerce_to_schema_with_defs(value, schema, &defs)
}

fn coerce_to_schema_with_defs(value: Value, schema: &Value, defs: &Map<String, Value>) -> Value {
    coerce_inner(value, schema, defs, 0)
}

fn coerce_inner(value: Value, schema: &Value, defs: &Map<String, Value>, depth: usize) -> Value {
    if depth >= MAX_DEPTH {
        return value;
    }
    let (eff, allows_null) = unwrap_schema(schema, defs, depth);
    let mut types = allowed_types(eff);
    if allows_null && !types.iter().any(|t| t == "null") {
        types.push("null".to_string());
    }
    let coerced = coerce_value(value, &types);
    recurse_structure(coerced, eff, defs, depth)
}

fn is_null_schema(schema: &Value) -> bool {
    schema.get("type").and_then(Value::as_str) == Some("null")
        || schema.get("const") == Some(&Value::Null)
}

fn node_allows_null(schema: &Value) -> bool {
    if is_null_schema(schema) {
        return true;
    }
    if let Some(Value::Array(types)) = schema.get("type")
        && types.iter().any(|t| t.as_str() == Some("null"))
    {
        return true;
    }
    false
}

/// Follow `$ref`, single-element `allOf`, and single-non-null `anyOf`/`oneOf`
/// wrappers (as emitted by `schemars` for nested structs and `Option<T>`),
/// returning `(effective_schema, allows_null)`.
fn unwrap_schema<'a>(
    mut schema: &'a Value,
    defs: &'a Map<String, Value>,
    depth: usize,
) -> (&'a Value, bool) {
    let mut allows_null = false;
    for _ in 0..MAX_DEPTH.saturating_sub(depth) {
        allows_null |= node_allows_null(schema);

        if let Some(ref_str) = schema.get("$ref").and_then(Value::as_str)
            && let Some(name) = schema_utils::resolve_ref_name(ref_str)
            && let Some(target) = defs.get(name)
        {
            schema = target;
            continue;
        }

        if let Some(branches) = schema
            .get("anyOf")
            .or_else(|| schema.get("oneOf"))
            .and_then(Value::as_array)
        {
            let mut non_null = Vec::new();
            for b in branches {
                if is_null_schema(b) {
                    allows_null = true;
                } else {
                    non_null.push(b);
                }
            }
            if non_null.len() == 1 {
                schema = non_null[0];
                continue;
            }
        }

        if let Some(all_of) = schema.get("allOf").and_then(Value::as_array)
            && all_of.len() == 1
        {
            schema = &all_of[0];
            continue;
        }

        break;
    }
    allows_null |= node_allows_null(schema);
    (schema, allows_null)
}

/// Read the declared JSON-Schema type names for an already-unwrapped node
/// (empty vec == unconstrained `"any"`).
fn allowed_types(schema: &Value) -> Vec<String> {
    match schema.get("type") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect(),
        _ => {
            // `schemars` emits `oneOf: [{"const": "a", ...}, ...]` for enums
            // with variant doc comments (no top-level `type` key).
            if let Some(branches) = schema
                .get("oneOf")
                .or_else(|| schema.get("anyOf"))
                .and_then(Value::as_array)
            {
                let non_null: Vec<Value> = branches
                    .iter()
                    .filter(|b| !is_null_schema(b))
                    .cloned()
                    .collect();
                if schema_utils::extract_enum_strings(&non_null).is_some() {
                    return vec!["string".to_string()];
                }
            }
            if schema.get("const").and_then(Value::as_str).is_some() {
                return vec!["string".to_string()];
            }
            Vec::new()
        }
    }
}

/// Pick the single non-null target type to coerce toward (scalars first).
fn pick_target(types: &[String]) -> Option<&str> {
    const PRIORITY: [&str; 6] = ["boolean", "integer", "number", "array", "object", "string"];
    for want in PRIORITY {
        if types.iter().any(|t| t == want) {
            return Some(want);
        }
    }
    types
        .iter()
        .find(|t| t.as_str() != "null")
        .map(String::as_str)
}

/// Attempt to coerce a single value toward its declared target type.
fn coerce_value(value: Value, types: &[String]) -> Value {
    if value.is_null() {
        // Never wrap `null` into `[null]` or invent a scalar. Non-required,
        // non-nullable object properties with `null` values are stripped in
        // `recurse_structure` so `#[serde(default)]` fires cleanly.
        return value;
    }
    let Some(target) = pick_target(types) else {
        return value; // unconstrained ("any") — don't guess
    };
    if matches_type(&value, types) {
        return value; // already the right kind
    }
    match (target, &value) {
        ("boolean", Value::String(s)) => parse_bool_str(s).map(Value::Bool).unwrap_or(value),
        ("integer", Value::String(s)) => parse_number_str(s, true).unwrap_or(value),
        ("integer", Value::Number(n)) => n.as_f64().and_then(f64_to_integer_value).unwrap_or(value),
        ("number", Value::String(s)) => parse_number_str(s, false).unwrap_or(value),
        ("array", v) if !v.is_array() => {
            // A JSON string that decodes to an array is a double-serialized list.
            if let Value::String(s) = v
                && let Ok(parsed) = serde_json::from_str::<Value>(s.trim())
                && parsed.is_array()
            {
                return parsed;
            }
            // Otherwise treat it as a single-element list.
            Value::Array(vec![value])
        }
        ("object", Value::String(s)) => serde_json::from_str::<Value>(s.trim())
            .ok()
            .filter(Value::is_object)
            .unwrap_or(value),
        _ => value,
    }
}

/// Does `value` already satisfy any of the declared `types`?
fn matches_type(value: &Value, types: &[String]) -> bool {
    let actual = match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        // Integers satisfy both "integer" and "number".
        Value::Number(n) if n.is_i64() || n.is_u64() => {
            return types.iter().any(|t| t == "integer" || t == "number");
        }
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    };
    types.iter().any(|t| t == actual)
}

fn parse_bool_str(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "1" | "yes" => Some(true),
        "false" | "0" | "no" => Some(false),
        _ => None,
    }
}

/// Convert a finite whole-number `f64` to an exact integer JSON `Value` (`u64`
/// or `i64`), avoiding float-backed `serde_json::Number`s that serde rejects
/// when deserializing into integer Rust fields (e.g. scientific-notation seeds
/// like `"9.876543210987654e+15"` or whole floats like `5.0`).
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn f64_to_integer_value(f: f64) -> Option<Value> {
    if !f.is_finite() || f.fract() != 0.0 {
        return None;
    }
    // Both bounds are exact in IEEE-754 f64; strictly below `2^64` guarantees
    // `f as u64` does not saturate.
    const TWO_POW_64: f64 = 18_446_744_073_709_551_616.0;
    const NEG_TWO_POW_63: f64 = -9_223_372_036_854_775_808.0;
    if (0.0..TWO_POW_64).contains(&f) {
        return Some(Value::from(f as u64));
    }
    if (NEG_TWO_POW_63..0.0).contains(&f) {
        return Some(Value::from(f as i64));
    }
    None
}

fn parse_number_str(s: &str, want_integer: bool) -> Option<Value> {
    let t = s.trim();
    if let Ok(i) = t.parse::<i64>() {
        return Some(Value::from(i));
    }
    if let Ok(u) = t.parse::<u64>() {
        return Some(Value::from(u));
    }
    let f = t.parse::<f64>().ok()?;
    if !f.is_finite() {
        return None;
    }
    if want_integer {
        f64_to_integer_value(f)
    } else {
        serde_json::Number::from_f64(f).map(Value::Number)
    }
}

/// Recurse into object properties / array items, coercing each child against its
/// own sub-schema. Unknown properties and unconstrained children are left as-is.
fn recurse_structure(
    value: Value,
    schema: &Value,
    defs: &Map<String, Value>,
    depth: usize,
) -> Value {
    match value {
        Value::Object(mut map) => {
            let props = schema.get("properties").and_then(Value::as_object);
            let addl = schema.get("additionalProperties").filter(|v| v.is_object());
            if props.is_none() && addl.is_none() {
                return Value::Object(map);
            }
            let required = schema.get("required").and_then(Value::as_array);
            let is_required =
                |key: &str| required.is_some_and(|req| req.iter().any(|r| r.as_str() == Some(key)));

            for (k, v) in std::mem::take(&mut map) {
                let sub = props.and_then(|p| p.get(&k)).or(addl);
                let Some(sub) = sub else {
                    map.insert(k, v);
                    continue;
                };
                if v.is_null() && !is_required(&k) {
                    let (_, sub_allows_null) = unwrap_schema(sub, defs, depth + 1);
                    if !sub_allows_null {
                        // Omit explicit `null` for non-required, non-nullable
                        // properties so `#[serde(default)]` (including custom
                        // defaults like `default_true`) fires cleanly.
                        continue;
                    }
                }
                map.insert(k, coerce_inner(v, sub, defs, depth + 1));
            }
            Value::Object(map)
        }
        Value::Array(items) => match schema.get("items").filter(|v| v.is_object()) {
            Some(it) => {
                let (eff_item, _) = unwrap_schema(it, defs, depth + 1);
                let item_expects_object = pick_target(&allowed_types(eff_item)) == Some("object");

                let mut out = Vec::with_capacity(items.len());
                for x in items {
                    // When an array of objects contains a double-serialized
                    // JSON array string (e.g. `[{"a":1}, "[{\"a\":2}]"]`),
                    // splice its elements into the parent array. We intentionally
                    // restrict this to object-typed items so string arrays like
                    // CLI `args: ["--json", "[1,2]"]` are never altered.
                    if item_expects_object
                        && let Value::String(ref s) = x
                        && s.trim().starts_with('[')
                        && let Ok(Value::Array(nested)) = serde_json::from_str::<Value>(s.trim())
                    {
                        for elem in nested {
                            out.push(coerce_inner(elem, it, defs, depth + 1));
                        }
                        continue;
                    }
                    out.push(coerce_inner(x, it, defs, depth + 1));
                }
                Value::Array(out)
            }
            None => Value::Array(items),
        },
        other => other,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use serde::Deserialize;
    use serde_json::json;

    #[test]
    fn coerce_bool_from_string() {
        let schema = json!({"type":"object","properties":{"flag":{"type":"boolean"}}});
        for (input, expected) in [
            (json!("true"), true),
            (json!("false"), false),
            (json!("1"), true),
            (json!("0"), false),
            (json!("YES"), true),
            (json!("No"), false),
        ] {
            let out = coerce_to_schema(json!({"flag": input}), &schema);
            assert_eq!(out["flag"], json!(expected), "input was {input}");
        }
    }

    #[test]
    fn coerce_leaves_real_bool_and_string_fields_alone() {
        let bool_schema = json!({"type":"object","properties":{"flag":{"type":"boolean"}}});
        assert_eq!(
            coerce_to_schema(json!({"flag": true}), &bool_schema)["flag"],
            json!(true)
        );

        // A field declared as "string" must keep its value even if it is "true".
        let str_schema = json!({"type":"object","properties":{"name":{"type":"string"}}});
        assert_eq!(
            coerce_to_schema(json!({"name": "true"}), &str_schema)["name"],
            json!("true")
        );
    }

    #[test]
    fn coerce_leaves_nullable_null_untouched_and_omits_non_nullable_optional_null() {
        let nullable = json!({"type":"object","properties":{"flag":{"type":["boolean","null"]}}});
        let out = coerce_to_schema(json!({"flag": null}), &nullable);
        assert_eq!(out["flag"], Value::Null);

        let non_nullable_opt = json!({
            "type": "object",
            "properties": {
                "tags": {"type": "array", "items": {"type": "string"}},
                "req_tags": {"type": "array", "items": {"type": "string"}}
            },
            "required": ["req_tags"]
        });
        let out = coerce_to_schema(json!({"tags": null, "req_tags": null}), &non_nullable_opt);
        // Optional non-nullable `tags: null` is omitted so `#[serde(default)]` fires.
        assert!(out.as_object().unwrap().get("tags").is_none());
        // Required non-nullable `req_tags: null` stays `null` (NOT `[null]`) so serde errors cleanly.
        assert_eq!(out["req_tags"], Value::Null);
    }

    #[test]
    fn coerce_integer_from_string_sci_notation_and_whole_float() {
        let schema = json!({"type":"object","properties":{"n":{"type":"integer"}}});
        for (input, expected) in [
            (json!("8"), json!(8)),
            (json!("-3"), json!(-3)),
            (json!("8080"), json!(8080)),
            (json!("5.0"), json!(5)),
            (json!(5.0), json!(5)),
            (json!("9.876543210987654e+15"), json!(9876543210987654_u64)),
            (
                json!("17000000000000000000"),
                json!(17000000000000000000_u64),
            ),
        ] {
            let out = coerce_to_schema(json!({"n": input}), &schema);
            assert_eq!(out["n"], expected, "input was {input}");
            // Must be an actual integer JSON number, never float-backed.
            let num = out["n"].as_number().expect("expected number");
            assert!(
                num.is_i64() || num.is_u64(),
                "expected integer JSON number for {input}, got {num}"
            );
        }

        // Fractional floats must NOT be coerced into integers.
        let frac_str = coerce_to_schema(json!({"n": "42.5"}), &schema);
        assert_eq!(frac_str["n"], json!("42.5"));
        let frac_num = coerce_to_schema(json!({"n": 42.5}), &schema);
        assert_eq!(frac_num["n"], json!(42.5));
    }

    #[test]
    fn coerce_single_value_into_array_and_stringified_collections() {
        let list_schema = json!({"type":"object","properties":{"items":{"type":"array","items":{"type":"string"}}}});
        assert_eq!(
            coerce_to_schema(json!({"items": "*.rs"}), &list_schema)["items"],
            json!(["*.rs"])
        );
        assert_eq!(
            coerce_to_schema(json!({"items": "[\"a\", \"b\"]"}), &list_schema)["items"],
            json!(["a", "b"])
        );
        // String arrays containing JSON-looking literals must stay intact.
        assert_eq!(
            coerce_to_schema(json!({"items": ["--json", "[1, 2]"]}), &list_schema)["items"],
            json!(["--json", "[1, 2]"])
        );

        let obj_schema = json!({"type":"object","properties":{"cfg":{"type":"object"}}});
        assert_eq!(
            coerce_to_schema(json!({"cfg": "{\"a\": 1}"}), &obj_schema)["cfg"],
            json!({"a": 1})
        );
    }

    #[test]
    fn coerce_does_not_touch_free_form_map_values() {
        let schema = json!({
            "type": "object",
            "properties": {"headers": {"type": "object", "additionalProperties": {"type": "string"}}}
        });
        let out = coerce_to_schema(
            json!({"headers": {"Authorization": "true", "X-Port": "8080"}}),
            &schema,
        );
        assert_eq!(out["headers"]["Authorization"], json!("true"));
        assert_eq!(out["headers"]["X-Port"], json!("8080"));
    }

    #[test]
    fn coerce_resolves_refs_anyof_and_nested_object_arrays() {
        let schema = json!({
            "type": "object",
            "properties": {
                "items": { "type": "array", "items": { "$ref": "#/$defs/Item" } },
                "opt_item": { "anyOf": [{ "$ref": "#/$defs/Item" }, { "type": "null" }] }
            },
            "$defs": {
                "Item": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string" },
                        "weight": { "type": ["number", "null"] },
                        "enabled": { "type": "boolean" }
                    },
                    "required": ["name"]
                }
            }
        });

        // Native array with stringified nested fields + stringified element + spliced array element
        let out = coerce_to_schema(
            json!({
                "items": [
                    {"name": "a", "weight": "1.5", "enabled": "true"},
                    "{\"name\": \"b\", \"weight\": \"0.5\", \"enabled\": \"false\"}",
                    "[{\"name\": \"c\", \"weight\": \"2\"}]"
                ],
                "opt_item": "{\"name\": \"solo\", \"weight\": \"0.25\", \"enabled\": \"1\"}"
            }),
            &schema,
        );
        assert_eq!(out["items"][0]["weight"], json!(1.5));
        assert_eq!(out["items"][0]["enabled"], json!(true));
        assert_eq!(out["items"][1]["name"], json!("b"));
        assert_eq!(out["items"][1]["weight"], json!(0.5));
        assert_eq!(out["items"][1]["enabled"], json!(false));
        assert_eq!(out["items"][2]["name"], json!("c"));
        assert_eq!(out["items"][2]["weight"], json!(2));
        assert_eq!(out["opt_item"]["name"], json!("solo"));
        assert_eq!(out["opt_item"]["weight"], json!(0.25));
        assert_eq!(out["opt_item"]["enabled"], json!(true));

        // Stringified single object passed where array of `$ref` objects is expected
        let solo = coerce_to_schema(
            json!({"items": "{\"name\": \"one\", \"weight\": \"0.9\"}"}),
            &schema,
        );
        assert_eq!(solo["items"][0]["name"], json!("one"));
        assert_eq!(solo["items"][0]["weight"], json!(0.9));
    }

    #[test]
    fn coerce_leaves_unparseable_string_for_serde_error() {
        let schema = json!({"type":"object","properties":{"flag":{"type":"boolean"}}});
        assert_eq!(
            coerce_to_schema(json!({"flag": "maybe"}), &schema)["flag"],
            json!("maybe")
        );
    }

    #[derive(Deserialize, JsonSchema, Debug, PartialEq)]
    struct NestedItem {
        name: String,
        #[serde(default)]
        strength: Option<f64>,
        #[serde(default)]
        start_line: Option<usize>,
    }

    fn default_true() -> bool {
        true
    }

    #[derive(Deserialize, JsonSchema, Debug)]
    struct DemoArgs {
        #[serde(default)]
        flag: bool,
        #[serde(default = "default_true")]
        keep: bool,
        #[serde(default)]
        count: Option<u64>,
        #[serde(default)]
        ratio: Option<f64>,
        #[serde(default)]
        tags: Vec<String>,
        #[serde(default)]
        items: Vec<NestedItem>,
        #[serde(default)]
        extra: Option<NestedItem>,
    }

    #[test]
    fn parse_args_coerces_real_struct_with_nested_refs_sci_notation_and_nulls() {
        let args = parse_args::<DemoArgs>(
            &json!({
                "flag": "true",
                "keep": null,
                "count": "9.876543210987654e+15",
                "ratio": "0.75",
                "tags": null,
                "items": "[{\"name\": \"a\", \"strength\": \"1.0\", \"start_line\": \"42\"}]",
                "extra": "{\"name\": \"b\", \"strength\": \"0.5\"}"
            }),
            "demo",
        )
        .unwrap();
        assert!(args.flag);
        assert!(args.keep, "null on default_true field must preserve true");
        assert_eq!(args.count, Some(9_876_543_210_987_654));
        assert_eq!(args.ratio, Some(0.75));
        assert!(args.tags.is_empty());
        assert_eq!(
            args.items,
            vec![NestedItem {
                name: "a".into(),
                strength: Some(1.0),
                start_line: Some(42),
            }]
        );
        assert_eq!(
            args.extra,
            Some(NestedItem {
                name: "b".into(),
                strength: Some(0.5),
                start_line: None,
            })
        );
    }

    #[test]
    fn parse_args_rejects_invalid_types_and_fractional_integers() {
        assert!(parse_args::<DemoArgs>(&json!({ "flag": "maybe" }), "demo").is_err());
        assert!(parse_args::<DemoArgs>(&json!({ "count": "42.5" }), "demo").is_err());
        assert!(parse_args::<DemoArgs>(&json!({ "count": 42.5 }), "demo").is_err());
        assert!(parse_args::<DemoArgs>(&json!({ "ratio": "hello" }), "demo").is_err());
        assert!(parse_args::<DemoArgs>(&json!({ "ratio": true }), "demo").is_err());
        assert!(parse_args::<DemoArgs>(&json!({ "tags": 42 }), "demo").is_err());
    }

    #[test]
    fn parse_args_handles_real_tool_args_end_to_end() {
        use crate::tools::{
            ask_user::AskUserArgs, executor::load_tools::LoadToolsArgs, image_gen::ImageGenArgs,
            search::SearchArgs,
        };

        // LoadToolsArgs: single string and stringified array both work.
        let lt_single: LoadToolsArgs =
            parse_args(&json!({ "names": "git" }), "load_tools").unwrap();
        assert_eq!(lt_single.names, vec!["git"]);
        let lt_str_arr: LoadToolsArgs =
            parse_args(&json!({ "names": "[\"git\", \"cargo\"]" }), "load_tools").unwrap();
        assert_eq!(lt_str_arr.names, vec!["git", "cargo"]);
        // Required `names: null` must still fail cleanly (not turn into `[null]`).
        assert!(parse_args::<LoadToolsArgs>(&json!({ "names": null }), "load_tools").is_err());

        // AskUserArgs: single string, stringified array, and null options.
        let ask_single: AskUserArgs = parse_args(
            &json!({ "question": "Proceed?", "options": "Yes" }),
            "ask_user",
        )
        .unwrap();
        assert_eq!(ask_single.options, Some(vec!["Yes".to_string()]));
        let ask_null: AskUserArgs = parse_args(
            &json!({ "question": "Proceed?", "options": null }),
            "ask_user",
        )
        .unwrap();
        assert_eq!(ask_null.options, None);

        // SearchArgs: `null` on `#[serde(default)] Vec<String>` must default to empty.
        let search_args: SearchArgs = parse_args(
            &json!({
                "pattern": "foo",
                "include": null,
                "exclude": "*.lock",
                "fixed_strings": "true",
                "context_lines": "3"
            }),
            "search",
        )
        .unwrap();
        let _ = search_args;

        // ImageGenArgs: scientific notation seed, stringified single LoRA object,
        // whole-float width, stringified bool, preset/latent_type/slg, and null reference_images.
        let img_args: ImageGenArgs = parse_args(
            &json!({
                "action": "txt2img",
                "preset": "moss_image",
                "latent_type": "flux2",
                "slg": "true",
                "prompt": "a forest",
                "width": 1024.0,
                "seed": "9.876543210987654e+15",
                "lora": "true",
                "wait": "false",
                "reference_images": null,
                "loras": "{\"name\": \"solo.safetensors\", \"strength\": \"0.9\"}"
            }),
            "image_gen",
        )
        .unwrap();
        let _ = img_args;
    }
}
