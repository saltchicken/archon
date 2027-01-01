//! `comfyui` — inspect and manage a ComfyUI server (`history`, `queue`,
//! `models`, `system_stats`, `free`, `interrupt`, `fetch_output`), plus the
//! shared ComfyUI HTTP/media helpers in [`client`] used by `image_gen`,
//! `video_gen`, and `audio_gen`.

mod client;
mod control;
mod inspect;

pub use client::LoraSpec;
pub(super) use client::*;
pub(crate) use client::{
    create_media_temp_dir, resolve_audio_output_dir, resolve_image_output_dir,
    resolve_media_temp_dir, resolve_video_output_dir,
};
pub(super) use inspect::{
    ModelScope, ModelsListRequest, format_list_models_label, list_models_for_scope,
};

use super::{AsyncTool, ToolContext, ToolMeta};
use crate::config::Config;
use anyhow::Result;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Map, Value};
use std::fmt::Write as _;

// ── Actions & Args ───────────────────────────────────────────────────────────

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum ComfyUiAction {
    /// Inspect recent ComfyUI runs (`GET /history?max_items=N`) or a specific
    /// `prompt_id` (`GET /history/{prompt_id}`): status, duration, error
    /// details, extracted models/LoRAs/prompts/sampler settings, and outputs.
    /// Pass `raw_json=true` for the raw, unprocessed JSON response body.
    #[default]
    History,
    /// Inspect ComfyUI's live execution queue (`GET /queue`): currently running
    /// and pending prompts (including runs started outside Archon).
    Queue,
    /// List installed models on ComfyUI (`GET /models` / `GET /models/{folder}`,
    /// with `/object_info` fallback), filterable by `scope`
    /// (`all`/`image`/`video`/`audio`/`unassigned`), `folder`, and `query`.
    Models,
    /// Inspect ComfyUI server versions, system RAM, and GPU/VRAM usage
    /// (`GET /system_stats`).
    #[serde(rename = "system_stats")]
    SystemStats,
    /// Ask ComfyUI to unload cached models and/or free execution memory
    /// (`POST /free`).
    Free,
    /// Interrupt the currently running ComfyUI execution (`POST /interrupt`),
    /// cancel a specific `prompt_id`, and/or clear pending queue items
    /// (`clear_queue=true`).
    Interrupt,
    /// Download output image/video/audio files from a ComfyUI history run
    /// (`prompt_id`, or the latest run when omitted) into Archon's configured
    /// output directories so they can be viewed inline or reused.
    #[serde(rename = "fetch_output")]
    FetchOutput,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ComfyUiArgs {
    /// The `comfyui` action to run (`history`, `queue`, `models`,
    /// `system_stats`, `free`, `interrupt`, or `fetch_output`). Defaults to
    /// `history`.
    #[serde(default)]
    action: ComfyUiAction,
    /// Specific ComfyUI `prompt_id` for `history`, `interrupt`, or
    /// `fetch_output`. Omit for `history` to list recent runs, for `interrupt`
    /// to interrupt the currently active run, or for `fetch_output` to download
    /// outputs from the most recent run.
    #[serde(default)]
    prompt_id: String,
    /// Maximum number of runs to return for `history` (default `5`, max `50`),
    /// or maximum models shown per folder for `models` (default `50`, max
    /// `500`).
    #[serde(default)]
    limit: Option<usize>,
    /// For `history`: when `true` and inspecting a single run (via `prompt_id`
    /// or `limit=1`), include the full prompt text and pretty-printed raw
    /// prompt graph JSON.
    #[serde(default)]
    raw: Option<bool>,
    /// For `history`: when `true`, return the raw, unprocessed JSON response
    /// body from ComfyUI's `/history/{prompt_id}` or
    /// `/history?max_items=<limit>` endpoint verbatim (exactly the HTTP bytes,
    /// no reformatting) instead of the curated summary — a direct passthrough
    /// equivalent to `curl`. When `prompt_id` is omitted, `limit` (default `5`,
    /// max `50`) still sets `max_items`. Takes precedence over `raw`.
    #[serde(default)]
    raw_json: Option<bool>,
    /// For `models`: restrict listing to a modality scope (`all`, `image`,
    /// `video`, `audio`, or `unassigned`). Defaults to `all`. Scoped views
    /// apply `[comfyui.model_prefixes]` and group models by family prefix
    /// first, then folder, so image/video/audio models never mix.
    #[serde(default)]
    scope: ModelScope,
    /// For `models`: restrict listing to a single ComfyUI model folder (e.g.
    /// `"loras"`, `"diffusion_models"`, `"unet"`, `"vae"`, `"text_encoders"`,
    /// `"checkpoints"`). Omit to list all non-empty folders.
    #[serde(default)]
    folder: String,
    /// For `models`: case-insensitive substring filter applied to model
    /// filenames across the selected folder (or all folders when `folder` is
    /// omitted).
    #[serde(default)]
    query: String,
    /// For `free`: whether to unload cached models from VRAM (default `true`).
    #[serde(default)]
    unload_models: Option<bool>,
    /// For `free`: whether to free execution memory/cache (default `true`).
    #[serde(default)]
    free_memory: Option<bool>,
    /// For `interrupt`: when `true`, also clear all pending jobs from ComfyUI's
    /// queue (`POST /queue {"clear": true}`). Default `false`.
    #[serde(default)]
    clear_queue: Option<bool>,
    /// Optional ComfyUI server base URL (overrides `[comfyui] server_url` in
    /// config).
    #[serde(default)]
    server_url: String,
}

// ── Tool registration & display ──────────────────────────────────────────────

pub struct Tool;

impl ToolMeta for Tool {
    const NAME: &'static str = "comfyui";
    const DESCRIPTION: &'static str = "Inspect and manage a ComfyUI server configured under `[comfyui]` in config. Actions: `history` (inspect recent runs or a specific `prompt_id` — status, duration, error details, models/LoRAs/prompts/sampler params, and outputs; pass `limit=1` for the last run, `raw=true` for the full prompt graph, or `raw_json=true` for the raw unprocessed JSON response body), `queue` (live running and pending jobs on the server), `models` (list installed models from `/models` with `/object_info` fallback, filterable by `scope=all|image|video|audio|unassigned`, `folder=`, and `query=`; scoped views apply `[comfyui.model_prefixes]` and group by family prefix first), `system_stats` (GPU/VRAM, RAM, ComfyUI/PyTorch/Python versions), `free` (unload models and/or free VRAM via `/free`), `interrupt` (interrupt current run, cancel a specific `prompt_id`, and/or `clear_queue=true`), and `fetch_output` (download outputs from `prompt_id` or the latest run into Archon's local image/video output directory).";
    const SUBACTIONS: &'static [&'static str] = &[
        "history",
        "queue",
        "models",
        "system_stats",
        "free",
        "interrupt",
        "fetch_output",
    ];
    const DEFAULT_ACTION: Option<&'static str> = Some("history");
    const PARAM_HINT: &'static str = "<history|queue|models|system_stats|free|interrupt|fetch_output> [prompt_id=...] [limit=5] [scope=all|image|video|audio|unassigned] [folder=loras] [query=...] [raw=true] [raw_json=true] [unload_models=true] [free_memory=true] [clear_queue=true]";
    const SHORT_SUMMARY: &'static str = "Inspect and manage a ComfyUI server (history, queue, models, system_stats, free, interrupt, fetch_output).";
    type Args = ComfyUiArgs;

    fn positional_keys(token: &str, map: &Map<String, Value>) -> &'static [&'static str] {
        if !map.contains_key("action") && Self::SUBACTIONS.contains(&token) {
            return &["action"];
        }
        match map
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("history")
        {
            "history" | "interrupt" | "fetch_output" => &["prompt_id"],
            "models" => &["folder", "query"],
            _ => &[],
        }
    }

    fn header_label(args: &Value) -> Option<String> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("history");
        match action {
            "history" => {
                let pid = args
                    .get("prompt_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if !pid.is_empty() {
                    let short: String = pid.chars().take(12).collect();
                    Some(format!("history [{short}]"))
                } else if let Some(limit) = args.get("limit").and_then(Value::as_u64) {
                    Some(format!("history (last {limit})"))
                } else {
                    Some("history".to_string())
                }
            }
            "models" => {
                let scope = args
                    .get("scope")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let folder = args
                    .get("folder")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let query = args
                    .get("query")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let scope_prefix = if !scope.is_empty() && !scope.eq_ignore_ascii_case("all") {
                    Some(scope)
                } else {
                    None
                };
                let detail = match (!folder.is_empty(), !query.is_empty()) {
                    (true, true) => Some(format!("{folder}: {query}")),
                    (true, false) => Some(folder.to_string()),
                    (false, true) => Some(format!("query={query}")),
                    (false, false) => None,
                };
                match (scope_prefix, detail) {
                    (Some(s), Some(d)) => Some(format!("models [{s}, {d}]")),
                    (Some(s), None) => Some(format!("models [{s}]")),
                    (None, Some(d)) => Some(format!("models [{d}]")),
                    (None, None) => Some("models".to_string()),
                }
            }
            "interrupt" => {
                let pid = args
                    .get("prompt_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                let clear = args
                    .get("clear_queue")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if !pid.is_empty() {
                    let short: String = pid.chars().take(12).collect();
                    Some(format!("interrupt [{short}]"))
                } else if clear {
                    Some("interrupt + clear_queue".to_string())
                } else {
                    Some("interrupt".to_string())
                }
            }
            "fetch_output" => {
                let pid = args
                    .get("prompt_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .trim();
                if !pid.is_empty() {
                    let short: String = pid.chars().take(12).collect();
                    Some(format!("fetch_output [{short}]"))
                } else {
                    Some("fetch_output [latest]".to_string())
                }
            }
            _ => Some(action.to_string()),
        }
    }

    fn format_approval(
        out: &mut String,
        _args: &Value,
        obj: &Map<String, Value>,
        config: &Config,
        _active_skill: Option<&str>,
    ) {
        let action = obj
            .get("action")
            .and_then(Value::as_str)
            .unwrap_or("history");
        let server_override = obj
            .get("server_url")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        let server = client::resolve_server_url(server_override, &config.comfyui);
        let _ = writeln!(out, "  action: {action}");
        let _ = writeln!(out, "  server: {server}");
        super::executor::approval::append_filtered_kvs(out, obj, &["action", "server_url"]);
    }

    fn format_result(_args: &Value, result: &str, _is_error: bool) -> String {
        result.to_string()
    }
}

impl AsyncTool for Tool {
    async fn execute(args: Self::Args, ctx: &ToolContext) -> Result<String> {
        match args.action {
            ComfyUiAction::History => inspect::run_history(&args, ctx).await,
            ComfyUiAction::Queue => inspect::run_queue(&args, ctx).await,
            ComfyUiAction::Models => inspect::run_models(&args, ctx).await,
            ComfyUiAction::SystemStats => inspect::run_system_stats(&args, ctx).await,
            ComfyUiAction::Free => control::run_free(&args, ctx).await,
            ComfyUiAction::Interrupt => control::run_interrupt(&args, ctx).await,
            ComfyUiAction::FetchOutput => control::run_fetch_output(&args, ctx).await,
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::config::Config;
    use crate::tools::{AsyncTool, ToolCall, ToolContext, ToolFunction, is_auto_approved};
    use axum::{
        Json, Router,
        extract::Path as AxumPath,
        http::StatusCode,
        routing::{get, post},
    };
    use serde_json::json;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    use tokio::sync::Mutex;

    fn test_ctx(server_url: &str, out_dir: &std::path::Path) -> ToolContext {
        let mut cfg = Config::default();
        cfg.comfyui.server_url = server_url.to_string();
        cfg.comfyui.allow_private = true;
        cfg.comfyui.output_dir = out_dir.join("images").to_string_lossy().into_owned();
        cfg.comfyui.video_output_dir = out_dir.join("videos").to_string_lossy().into_owned();
        ToolContext {
            root: out_dir.to_path_buf(),
            active_skill: None,
            session_id: Some("comfyui-test-session".to_string()),
            session_tools: crate::tools::SessionToolState::default(),
            config: cfg,
            attachments: None,
            bg_tasks: None,
            max_output_size: 16_384,
        }
    }

    async fn spawn_mock_server(app: Router) -> (String, tokio::task::JoinHandle<()>) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}"), handle)
    }

    fn sample_krea2_graph() -> Value {
        json!({
            "1": { "class_type": "UNETLoader", "inputs": { "unet_name": "krea2/krea2_turbo_fp8_scaled.safetensors" } },
            "2": { "class_type": "CLIPLoader", "inputs": { "clip_name": "krea2/qwen3vl_4b_fp8_scaled.safetensors" } },
            "3": { "class_type": "VAELoader", "inputs": { "vae_name": "krea2/qwen_image_vae.safetensors" } },
            "4": { "class_type": "LoraLoaderModelOnly", "inputs": { "lora_name": "krea2/krea2_darkbrush.safetensors", "strength_model": 0.8 } },
            "5": {
                "class_type": "CLIPTextEncode",
                "_meta": { "title": "Positive Prompt" },
                "inputs": { "text": "misty pine forest at dawn, muted minimalist sketch style" }
            },
            "6": { "class_type": "EmptyLatentImage", "inputs": { "width": 1024, "height": 1024, "batch_size": 1 } },
            "7": {
                "class_type": "KSampler",
                "inputs": {
                    "seed": 424242,
                    "steps": 8,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0
                }
            },
            "8": { "class_type": "LoadImage", "inputs": { "image": "ref_input.png" } }
        })
    }

    fn sample_minimax_graph() -> Value {
        json!({
            "1": { "class_type": "UNETLoader", "inputs": { "unet_name": "minimax_h3/minimax_h3_fl2va.safetensors" } },
            "5": {
                "class_type": "MiniMaxH3ImageToVideo",
                "inputs": { "prompt": "slow dolly forward through rain", "width": 1344, "height": 768, "length": 124 }
            },
            "6": { "class_type": "RandomNoise", "inputs": { "noise_seed": 9999 } },
            "8": { "class_type": "KSamplerSelect", "inputs": { "sampler_name": "res_multistep" } },
            "9": { "class_type": "BasicScheduler", "inputs": { "scheduler": "simple", "steps": 20, "denoise": 1.0 } },
            "13": { "class_type": "CreateVideo", "inputs": { "fps": 24.0 } }
        })
    }

    #[test]
    fn validate_path_segment_rejects_traversal_and_special_chars() {
        assert_eq!(
            inspect::validate_path_segment("abc-123_XYZ", "prompt_id").unwrap(),
            "abc-123_XYZ"
        );
        assert_eq!(
            inspect::validate_path_segment(" diffusion_models ", "folder").unwrap(),
            "diffusion_models"
        );
        for bad in [
            "", " ", ".", "..", "a/b", "a\\b", "a?b=1", "a#b", "a%2fb", "a b",
        ] {
            assert!(
                inspect::validate_path_segment(bad, "test").is_err(),
                "expected '{bad}' to be rejected"
            );
        }
    }

    #[test]
    fn summarize_workflow_graph_handles_monolithic_and_modular_graphs() {
        let krea = inspect::summarize_workflow_graph(&sample_krea2_graph());
        assert_eq!(krea.node_count, 8);
        assert!(krea.models.contains(&(
            "unet".into(),
            "krea2/krea2_turbo_fp8_scaled.safetensors".into()
        )));
        assert_eq!(
            krea.loras,
            vec![("krea2/krea2_darkbrush.safetensors".into(), Some(0.8))]
        );
        assert_eq!(
            krea.prompts,
            vec![(
                "Positive Prompt".into(),
                "misty pine forest at dawn, muted minimalist sketch style".into()
            )]
        );
        assert_eq!(krea.sampling.seed, Some(424242));
        assert_eq!(krea.sampling.steps, Some(8));
        assert_eq!(krea.sampling.sampler_name.as_deref(), Some("euler"));
        assert_eq!(krea.dimensions.width, Some(1024));
        assert_eq!(krea.dimensions.height, Some(1024));
        assert_eq!(
            krea.input_media,
            vec![("image".into(), "ref_input.png".into())]
        );

        let vid = inspect::summarize_workflow_graph(&sample_minimax_graph());
        assert_eq!(vid.sampling.seed, Some(9999));
        assert_eq!(vid.sampling.steps, Some(20));
        assert_eq!(vid.sampling.sampler_name.as_deref(), Some("res_multistep"));
        assert_eq!(vid.sampling.scheduler.as_deref(), Some("simple"));
        assert_eq!(vid.dimensions.width, Some(1344));
        assert_eq!(vid.dimensions.height, Some(768));
        assert_eq!(vid.dimensions.length, Some(124));
        assert_eq!(vid.dimensions.fps, Some(24.0));
        assert_eq!(
            vid.prompts,
            vec![(
                "MiniMaxH3ImageToVideo".into(),
                "slow dolly forward through rain".into()
            )]
        );
    }

    #[test]
    fn parse_history_map_sorts_newest_first_and_extracts_errors() {
        // Deliberately use UUIDs where alphabetically larger ID is OLDER.
        let payload = json!({
            "zzz-older": {
                "prompt": [1, "zzz-older", sample_krea2_graph(), {}, []],
                "outputs": { "9": { "images": [{ "filename": "old.png", "subfolder": "", "type": "output" }] } },
                "status": {
                    "status_str": "success",
                    "completed": true,
                    "messages": [
                        ["execution_start", { "timestamp": 1_700_000_000_000_i64 }],
                        ["execution_cached", { "nodes": ["1", "2"] }],
                        ["execution_success", { "timestamp": 1_700_000_004_500_i64 }]
                    ]
                }
            },
            "aaa-newer-err": {
                "prompt": [2, "aaa-newer-err", sample_minimax_graph(), {}, []],
                "outputs": {},
                "status": {
                    "status_str": "error",
                    "completed": false,
                    "messages": [
                        ["execution_start", { "timestamp": 1_700_000_010_000_i64 }],
                        ["execution_error", {
                            "timestamp": 1_700_000_011_250_i64,
                            "node_id": "1",
                            "node_type": "UNETLoader",
                            "exception_type": "ValueError",
                            "exception_message": "Model not found: missing.safetensors"
                        }]
                    ]
                }
            }
        });

        let runs = inspect::parse_history_map(&payload);
        assert_eq!(runs.len(), 2);
        assert_eq!(runs[0].prompt_id, "aaa-newer-err");
        assert_eq!(runs[0].status_str, "error");
        let err = runs[0].error.as_ref().unwrap();
        assert_eq!(err.node_type.as_deref(), Some("UNETLoader"));
        assert_eq!(err.exception_type.as_deref(), Some("ValueError"));
        assert_eq!(err.message, "Model not found: missing.safetensors");

        assert_eq!(runs[1].prompt_id, "zzz-older");
        assert_eq!(runs[1].cached_nodes, 2);
        assert_eq!(runs[1].outputs.len(), 1);
    }

    #[test]
    fn tool_meta_positional_labels_approval_and_default_auto_approve() {
        let mut map = Map::new();
        assert_eq!(Tool::positional_keys("models", &map), &["action"]);
        map.insert("action".into(), json!("models"));
        assert_eq!(Tool::positional_keys("loras", &map), &["folder", "query"]);

        assert_eq!(
            Tool::header_label(&json!({ "action": "history", "limit": 1 })).as_deref(),
            Some("history (last 1)")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "models", "folder": "loras", "query": "krea" }))
                .as_deref(),
            Some("models [loras: krea]")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "interrupt", "clear_queue": true })).as_deref(),
            Some("interrupt + clear_queue")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "fetch_output" })).as_deref(),
            Some("fetch_output [latest]")
        );

        let cfg = Config::default();
        assert!(cfg.app.enabled_tools.iter().any(|t| t == "comfyui"));
        let rules: Vec<&str> = cfg.app.auto_approve.iter().map(String::as_str).collect();
        for read_only in ["history", "queue", "models", "system_stats"] {
            let call = ToolCall {
                function: ToolFunction {
                    name: "comfyui".into(),
                    arguments: json!({ "action": read_only }),
                },
                thought_signature: None,
            };
            assert!(
                is_auto_approved(&call, rules.iter().copied()),
                "expected comfyui:{read_only} to be auto-approved by default"
            );
        }
        for mutating in ["free", "interrupt", "fetch_output"] {
            let call = ToolCall {
                function: ToolFunction {
                    name: "comfyui".into(),
                    arguments: json!({ "action": mutating }),
                },
                thought_signature: None,
            };
            assert!(
                !is_auto_approved(&call, rules.iter().copied()),
                "expected comfyui:{mutating} to require approval by default"
            );
        }

        // Default action deserializes cleanly to History.
        let parsed: ComfyUiArgs = serde_json::from_value(json!({})).unwrap();
        assert_eq!(parsed.action, ComfyUiAction::History);

        let mut approval = String::new();
        let obj = json!({ "action": "free", "unload_models": true })
            .as_object()
            .unwrap()
            .clone();
        Tool::format_approval(&mut approval, &json!({}), &obj, &cfg, None);
        assert!(approval.contains("action: free"));
        assert!(approval.contains("server: http://localhost:8188"));
        assert!(approval.contains("unload_models: true"));
    }

    #[tokio::test]
    async fn mock_history_queue_stats_and_models_end_to_end() {
        let hist_payload = json!({
            "run-001": {
                "prompt": [10, "run-001", sample_krea2_graph(), {}, []],
                "outputs": { "9": { "images": [{ "filename": "Krea2_00001_.png", "subfolder": "", "type": "output" }] } },
                "status": {
                    "status_str": "success",
                    "completed": true,
                    "messages": [
                        ["execution_start", { "timestamp": 1_700_000_000_000_i64 }],
                        ["execution_success", { "timestamp": 1_700_000_003_200_i64 }]
                    ]
                }
            }
        });
        let queue_payload = json!({
            "queue_running": [[11, "run-002", sample_minimax_graph(), {}, []]],
            "queue_pending": [[12, "run-003", {}, {}, []]]
        });
        let stats_payload = json!({
            "system": {
                "os": "posix",
                "comfyui_version": "0.3.27",
                "pytorch_version": "2.6.0+cu126",
                "python_version": "3.12.9 (main)\nGCC",
                "ram_total": 68_719_476_736_u64,
                "ram_free": 34_359_738_368_u64
            },
            "devices": [{
                "name": "cuda:0 NVIDIA GeForce RTX 4090",
                "type": "cuda",
                "index": 0,
                "vram_total": 25_769_803_776_u64,
                "vram_free": 20_615_843_020_u64,
                "torch_vram_total": 2_147_483_648_u64,
                "torch_vram_free": 1_073_741_824_u64
            }]
        });

        let hist_one = hist_payload.clone();
        let app = Router::new()
            .route(
                "/api/history",
                get(move || async move { Json(hist_payload) }),
            )
            .route(
                "/api/history/{id}",
                get(move |AxumPath(id): AxumPath<String>| async move {
                    if id == "run-001" {
                        Json(hist_one)
                    } else {
                        Json(json!({}))
                    }
                }),
            )
            .route(
                "/api/queue",
                get(move || async move { Json(queue_payload) }),
            )
            .route(
                "/api/system_stats",
                get(move || async move { Json(stats_payload) }),
            )
            .route(
                "/api/models",
                get(|| async { Json(json!(["loras", "diffusion_models", "empty_dir"])) }),
            )
            .route(
                "/api/models/{folder}",
                get(|AxumPath(folder): AxumPath<String>| async move {
                    match folder.as_str() {
                        "loras" => Json(json!([
                            "krea2/darkbrush.safetensors",
                            "minimax_h3/turbo.safetensors"
                        ])),
                        "diffusion_models" => {
                            Json(json!(["krea2/krea2_turbo_fp8_scaled.safetensors"]))
                        }
                        _ => Json(json!([])),
                    }
                }),
            );

        let (base_url, handle) = spawn_mock_server(app).await;
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&base_url, tmp.path());

        // 1. history list
        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "history", "limit": 1 })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(
            out.contains("prompt_id=run-001 (#10) — status=success (3.20s)"),
            "got: {out}"
        );
        assert!(out.contains("Krea2_00001_.png"), "got: {out}");
        assert!(out.contains("seed=424242"), "got: {out}");

        // 2. history single with raw=true
        let args: ComfyUiArgs = serde_json::from_value(
            json!({ "action": "history", "prompt_id": "run-001", "raw": true }),
        )
        .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("Raw prompt graph:"), "got: {out}");
        assert!(out.contains("UNETLoader"), "got: {out}");

        // 2b. history raw_json=true returns the unprocessed JSON body verbatim
        let args: ComfyUiArgs = serde_json::from_value(
            json!({ "action": "history", "prompt_id": "run-001", "raw_json": true }),
        )
        .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("\"status_str\":\"success\""), "got: {out}");
        assert!(out.contains("execution_success"), "got: {out}");
        // The curated summary header must be absent in passthrough mode.
        assert!(!out.contains("— status="), "got: {out}");
        assert!(!out.contains("Raw prompt graph:"), "got: {out}");

        // 3. history missing id
        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "history", "prompt_id": "nope" })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("No ComfyUI history entry found"), "got: {out}");

        // 4. queue
        let args: ComfyUiArgs = serde_json::from_value(json!({ "action": "queue" })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(
            out.contains("ComfyUI queue (1 running, 1 pending)"),
            "got: {out}"
        );
        assert!(out.contains("prompt_id=run-002 (#11)"), "got: {out}");
        assert!(out.contains("prompt_id=run-003 (#12)"), "got: {out}");

        // 5. system_stats
        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "system_stats" })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("comfyui: 0.3.27"), "got: {out}");
        assert!(out.contains("RTX 4090"), "got: {out}");
        assert!(out.contains("24.00 GiB total"), "got: {out}");

        // 6. models all + query filter + single folder
        let args: ComfyUiArgs = serde_json::from_value(json!({ "action": "models" })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("### loras (2)"), "got: {out}");
        assert!(out.contains("### diffusion_models (1)"), "got: {out}");
        assert!(out.contains("Empty folders: empty_dir"), "got: {out}");

        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "models", "query": "krea2" })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("krea2/darkbrush.safetensors"), "got: {out}");
        assert!(!out.contains("minimax_h3/turbo.safetensors"), "got: {out}");

        let args: ComfyUiArgs = serde_json::from_value(
            json!({ "action": "models", "folder": "loras", "query": "turbo" }),
        )
        .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("minimax_h3/turbo.safetensors"), "got: {out}");
        assert!(!out.contains("darkbrush"), "got: {out}");

        handle.abort();
    }

    #[tokio::test]
    async fn models_falls_back_to_object_info_on_404() {
        let app = Router::new()
            .route("/api/models", get(|| async { StatusCode::NOT_FOUND }))
            .route(
                "/api/object_info",
                get(|| async {
                    Json(json!({
                        "UNETLoader": {
                            "input": { "required": { "unet_name": [["flux/dev.safetensors"], {}] } }
                        },
                        "LoraLoaderModelOnly": {
                            "input": { "required": { "lora_name": [["style/ink.safetensors"], {}] } }
                        }
                    }))
                }),
            );

        let (base_url, handle) = spawn_mock_server(app).await;
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&base_url, tmp.path());

        let args: ComfyUiArgs = serde_json::from_value(json!({ "action": "models" })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("/object_info fallback"), "got: {out}");
        assert!(out.contains("flux/dev.safetensors"), "got: {out}");
        assert!(out.contains("style/ink.safetensors"), "got: {out}");

        handle.abort();
    }

    #[tokio::test]
    async fn models_scope_isolates_image_video_audio_and_unassigned() {
        let app = Router::new()
            .route(
                "/api/models",
                get(|| async {
                    Json(json!([
                        "diffusion_models",
                        "unet",
                        "text_encoders",
                        "vae",
                        "loras",
                        "checkpoints",
                        "audio_encoders"
                    ]))
                }),
            )
            .route(
                "/api/models/{folder}",
                get(|AxumPath(folder): AxumPath<String>| async move {
                    match folder.as_str() {
                        // `unet` mirrors `diffusion_models` to verify alias deduplication.
                        "diffusion_models" | "unet" => Json(json!([
                            "krea2/krea2_turbo_fp8_scaled.safetensors",
                            "moss_image/moss_image_sft_int8_convrot.safetensors",
                            "minimax_h3/minimax_h3_fl2va.safetensors",
                            "misc_experiment.gguf"
                        ])),
                        "text_encoders" => Json(json!([
                            "krea2/qwen3vl_4b.safetensors",
                            "minimax_h3/qwen3vl_32b.safetensors"
                        ])),
                        "vae" => Json(json!([
                            "krea2/qwen_image_vae.safetensors",
                            "minimax_h3/minimax_h3_video_vae.safetensors"
                        ])),
                        "loras" => Json(json!([
                            "krea2/darkbrush.safetensors",
                            "minimax_h3/turbo.safetensors",
                            "yue2/ar_lora_inst_v3abc.safetensors",
                            "orphan_style.safetensors"
                        ])),
                        "checkpoints" => Json(json!([
                            "yue2/yue2_3b_int8_convrot.safetensors",
                            "sdxl_base.safetensors"
                        ])),
                        "audio_encoders" => Json(json!(["sheetsage2_bf16.safetensors"])),
                        _ => Json(json!([])),
                    }
                }),
            )
            .route(
                "/api/object_info/{node}",
                get(|AxumPath(node): AxumPath<String>| async move {
                    match node.as_str() {
                        "YuE2Options" => Json(json!({
                            "YuE2Options": {
                                "input": {
                                    "optional": {
                                        "checkpoint": [[
                                            "auto",
                                            "checkpoints/yue2/yue2_3b_bf16.safetensors",
                                            "checkpoints/sdxl/other.safetensors"
                                        ]]
                                    }
                                }
                            }
                        })),
                        "YuE2GenerateMusic" | "YuE2LoRA" => Json(json!({ node: {} })),
                        _ => Json(json!({})),
                    }
                }),
            );

        let (base_url, handle) = spawn_mock_server(app).await;
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&base_url, tmp.path());

        // 1. Image scope: prefix-grouped, hides video/audio/orphan, dedups `unet` alias.
        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "models", "scope": "image" })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("### krea2/ (4)"), "got:\n{out}");
        assert!(out.contains("### moss_image/ (1)"), "got:\n{out}");
        assert!(out.contains("krea2/darkbrush.safetensors"), "got:\n{out}");
        assert!(
            !out.contains("minimax_h3/"),
            "video leaked into image:\n{out}"
        );
        assert!(!out.contains("yue2/"), "audio leaked into image:\n{out}");
        assert!(
            !out.contains("misc_experiment.gguf"),
            "unassigned leaked:\n{out}"
        );
        assert!(
            !out.contains("unet ("),
            "duplicate unet alias leaked:\n{out}"
        );
        assert!(
            out.contains("outside configured image prefixes hidden"),
            "got:\n{out}"
        );

        // 2. Video scope: only minimax_h3/ models, no image/audio models.
        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "models", "scope": "video" })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("### minimax_h3/ (4)"), "got:\n{out}");
        assert!(out.contains("minimax_h3/turbo.safetensors"), "got:\n{out}");
        assert!(!out.contains("krea2/"), "image leaked into video:\n{out}");
        assert!(!out.contains("yue2/"), "audio leaked into video:\n{out}");

        // 3. Audio scope: yue2/ checkpoints + loras, unfiltered audio_encoders,
        //    prefix-filtered YuE2Options.checkpoint, and detected audio nodes.
        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "models", "scope": "audio" })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("### yue2/ (2)"), "got:\n{out}");
        assert!(
            out.contains("yue2/yue2_3b_int8_convrot.safetensors"),
            "got:\n{out}"
        );
        assert!(
            out.contains("yue2/ar_lora_inst_v3abc.safetensors"),
            "got:\n{out}"
        );
        assert!(out.contains("### audio_encoders (1)"), "got:\n{out}");
        assert!(out.contains("sheetsage2_bf16.safetensors"), "got:\n{out}");
        assert!(
            out.contains("### YuE2Options.checkpoint (2)"),
            "got:\n{out}"
        );
        assert!(
            out.contains("checkpoints/yue2/yue2_3b_bf16.safetensors"),
            "got:\n{out}"
        );
        assert!(
            !out.contains("checkpoints/sdxl/other.safetensors"),
            "non-audio ckpt leaked:\n{out}"
        );
        assert!(
            out.contains("Detected audio nodes: YuE2GenerateMusic, YuE2LoRA, YuE2Options"),
            "got:\n{out}"
        );
        assert!(!out.contains("krea2/"), "image leaked into audio:\n{out}");
        assert!(
            !out.contains("minimax_h3/"),
            "video leaked into audio:\n{out}"
        );

        // 4. Unassigned scope: shows only models outside all configured prefixes
        //    (excluding inherently-audio `audio_encoders`).
        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "models", "scope": "unassigned" })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("misc_experiment.gguf"), "got:\n{out}");
        assert!(out.contains("orphan_style.safetensors"), "got:\n{out}");
        assert!(out.contains("sdxl_base.safetensors"), "got:\n{out}");
        assert!(!out.contains("krea2/"), "assigned image leaked:\n{out}");
        assert!(
            !out.contains("minimax_h3/"),
            "assigned video leaked:\n{out}"
        );
        assert!(!out.contains("yue2/"), "assigned audio leaked:\n{out}");
        assert!(
            !out.contains("sheetsage2_bf16.safetensors"),
            "audio_encoder leaked:\n{out}"
        );

        // 5. Header label reflects scope cleanly.
        assert_eq!(
            Tool::header_label(&json!({ "action": "models", "scope": "image" })).as_deref(),
            Some("models [image]")
        );
        assert_eq!(
            Tool::header_label(&json!({ "action": "models", "scope": "video", "folder": "loras" }))
                .as_deref(),
            Some("models [video, loras]")
        );

        handle.abort();
    }

    #[tokio::test]
    async fn mock_free_interrupt_and_fetch_output_end_to_end() {
        let free_body: Arc<Mutex<Option<Value>>> = Arc::new(Mutex::new(None));
        let queue_posts: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let interrupted = Arc::new(AtomicBool::new(false));

        let free_body_srv = free_body.clone();
        let queue_posts_srv = queue_posts.clone();
        let interrupted_srv = interrupted.clone();

        let app = Router::new()
            .route(
                "/api/free",
                post(move |Json(body): Json<Value>| async move {
                    *free_body_srv.lock().await = Some(body);
                    StatusCode::OK
                }),
            )
            .route(
                "/api/queue",
                get(|| async {
                    Json(json!({
                        "queue_running": [[1, "active-pid", {}, {}, []]],
                        "queue_pending": [[2, "pending-pid", {}, {}, []]]
                    }))
                })
                .post(move |Json(body): Json<Value>| async move {
                    queue_posts_srv.lock().await.push(body);
                    StatusCode::OK
                }),
            )
            .route(
                "/api/interrupt",
                post(move || async move {
                    interrupted_srv.store(true, Ordering::SeqCst);
                    StatusCode::OK
                }),
            )
            .route(
                "/api/history",
                get(|| async {
                    Json(json!({
                        "fetch-pid": {
                            "prompt": [5, "fetch-pid", {}, {}, []],
                            "outputs": {
                                "9": {
                                    "images": [{ "filename": "fetched_img.png", "subfolder": "", "type": "output" }]
                                },
                                "14": {
                                    "videos": [{ "filename": "fetched_clip.mp4", "subfolder": "video", "type": "output" }]
                                }
                            },
                            "status": { "status_str": "success", "completed": true, "messages": [] }
                        }
                    }))
                }),
            )
            .route(
                "/api/view",
                get(|| async { (StatusCode::OK, b"fake-media-bytes".as_slice()) }),
            );

        let (base_url, handle) = spawn_mock_server(app).await;
        let tmp = tempfile::tempdir().unwrap();
        let ctx = test_ctx(&base_url, tmp.path());

        // 1. free
        let args: ComfyUiArgs = serde_json::from_value(json!({ "action": "free" })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("unloaded cached models"), "got: {out}");
        assert_eq!(
            *free_body.lock().await,
            Some(json!({ "unload_models": true, "free_memory": true }))
        );

        // free rejects both false
        let bad_free: ComfyUiArgs = serde_json::from_value(
            json!({ "action": "free", "unload_models": false, "free_memory": false }),
        )
        .unwrap();
        assert!(Tool::execute(bad_free, &ctx).await.is_err());

        // 2. interrupt a pending-only prompt_id (must NOT call /interrupt)
        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "interrupt", "prompt_id": "pending-pid" }))
                .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("pending-pid"), "got: {out}");
        assert!(!interrupted.load(Ordering::SeqCst));

        // 3. interrupt the actively running prompt_id (MUST call /interrupt)
        let args: ComfyUiArgs = serde_json::from_value(
            json!({ "action": "interrupt", "prompt_id": "active-pid", "clear_queue": true }),
        )
        .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(
            out.contains("interrupted active run prompt_id=active-pid"),
            "got: {out}"
        );
        assert!(
            out.contains("cleared all remaining pending queue items"),
            "got: {out}"
        );
        assert!(interrupted.load(Ordering::SeqCst));
        let posts = queue_posts.lock().await;
        assert!(
            posts
                .iter()
                .any(|p| p == &json!({ "delete": ["active-pid"] }))
        );
        assert!(posts.iter().any(|p| p == &json!({ "clear": true })));

        // 4. fetch_output downloads image to images/ and video to videos/
        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "fetch_output" })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(
            out.contains("Fetched 2 output(s) from ComfyUI run prompt_id=fetch-pid"),
            "got: {out}"
        );
        let expected_img = tmp.path().join("images").join("fetched_img.png");
        let expected_vid = tmp.path().join("videos").join("fetched_clip.mp4");
        assert!(
            expected_img.is_file(),
            "expected image at {}",
            expected_img.display()
        );
        assert!(
            expected_vid.is_file(),
            "expected video at {}",
            expected_vid.display()
        );
        assert_eq!(
            client::last_generated_image("comfyui-test-session").as_deref(),
            Some(expected_img.as_path())
        );

        handle.abort();
    }

    #[tokio::test]
    async fn interrupt_cancels_matching_background_tasks_without_hooks() {
        use crate::engine::{
            BackgroundTaskEvent, BackgroundTaskSpawner, BackgroundTaskSpec, cancel_hook,
        };
        use std::sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
        };

        let app = Router::new()
            .route(
                "/api/queue",
                get(|| async {
                    Json(json!({
                        "queue_running": [[1, "active-pid", {}, {}, []]],
                        "queue_pending": [[2, "pending-pid", {}, {}, []]]
                    }))
                })
                .post(|| async { StatusCode::OK }),
            )
            .route("/api/interrupt", post(|| async { StatusCode::OK }));

        let (base_url, handle) = spawn_mock_server(app).await;
        let base_parsed = reqwest::Url::parse(&format!("{base_url}/")).unwrap();
        let other_base = reqwest::Url::parse("http://127.0.0.1:9999/").unwrap();
        let tmp = tempfile::tempdir().unwrap();
        let (spawner, mut bg_rx) = BackgroundTaskSpawner::new();
        let mut ctx = test_ctx(&base_url, tmp.path());
        ctx.bg_tasks = Some(spawner.clone());

        let hook_fired = Arc::new(AtomicBool::new(false));
        let spawn_tracked = |url: &reqwest::Url, pid: &str, flag: Option<Arc<AtomicBool>>| {
            let spec = BackgroundTaskSpec {
                session_id: "comfyui-test-session".into(),
                tool_name: "image_gen:txt2img".into(),
                label: format!("job {pid}"),
                include_in_context: true,
                external_key: Some(client::comfy_task_key(url, pid)),
                quiet_on_success: false,
            };
            let hook = flag.map(|f| {
                cancel_hook(move || async move {
                    f.store(true, Ordering::SeqCst);
                })
            });
            spawner.spawn_with_cancel(spec, hook, |_| async move {
                std::future::pending::<anyhow::Result<String>>().await
            })
        };

        // 1. Targeting a pending prompt_id cancels only that task (not active, not other server).
        let pending_id = spawn_tracked(&base_parsed, "pending-pid", Some(Arc::clone(&hook_fired)));
        let active_id = spawn_tracked(&base_parsed, "active-pid", Some(Arc::clone(&hook_fired)));
        let other_srv_id = spawn_tracked(&other_base, "pending-pid", None);
        let unrelated_id = spawn_tracked(&base_parsed, "other-pid", None);

        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "interrupt", "prompt_id": "pending-pid" }))
                .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(
            out.contains(&format!(
                "cancelled Archon background task(s): {pending_id}"
            )),
            "got: {out}"
        );
        let remaining: Vec<String> = spawner.snapshot().into_iter().map(|t| t.id).collect();
        assert_eq!(
            remaining,
            vec![
                active_id.clone(),
                other_srv_id.clone(),
                unrelated_id.clone()
            ]
        );

        // 2. Interrupt with no prompt_id + clear_queue cancels active + pending on this server,
        //    leaving the other-server task and unrelated task running.
        let pending2_id = spawn_tracked(&base_parsed, "pending-pid", Some(Arc::clone(&hook_fired)));
        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "interrupt", "clear_queue": true })).unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains(&pending2_id), "got: {out}");
        assert!(out.contains(&active_id), "got: {out}");

        let remaining: Vec<String> = spawner.snapshot().into_iter().map(|t| t.id).collect();
        assert_eq!(remaining, vec![other_srv_id, unrelated_id]);

        let mut removed = Vec::new();
        while let Ok(ev) = bg_rx.try_recv() {
            if let BackgroundTaskEvent::Removed { id } = ev {
                removed.push(id);
            }
        }
        assert!(removed.contains(&pending_id));
        assert!(removed.contains(&pending2_id));
        assert!(removed.contains(&active_id));

        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        assert!(
            !hook_fired.load(Ordering::SeqCst),
            "comfyui interrupt must not re-fire ComfyUI cancel hooks"
        );

        spawner.abort_all();
        handle.abort();
    }

    #[tokio::test]
    async fn fetch_output_skips_input_type_previews() {
        let tmp = tempfile::tempdir().unwrap();
        let app = Router::new()
            .route(
                "/api/history/p-ref",
                get(|| async {
                    Json(json!({
                        "p-ref": {
                            "prompt": [1, "p-ref", {}],
                            "outputs": {
                                "6": {
                                    "images": [{ "filename": "ref_source.mp4", "subfolder": "", "type": "input" }]
                                },
                                "19": {
                                    "videos": [{ "filename": "generated_clip.mp4", "subfolder": "video", "type": "output" }]
                                }
                            },
                            "status": { "status_str": "success", "completed": true, "messages": [] }
                        }
                    }))
                }),
            )
            .route("/api/view", get(|| async { b"VIDEO-BYTES".to_vec() }));

        let (base, handle) = spawn_mock_server(app).await;
        let ctx = test_ctx(&base, tmp.path());
        let args: ComfyUiArgs =
            serde_json::from_value(json!({ "action": "fetch_output", "prompt_id": "p-ref" }))
                .unwrap();
        let out = Tool::execute(args, &ctx).await.unwrap();
        assert!(out.contains("Fetched 1 output(s)"), "got:\n{out}");
        assert!(out.contains("generated_clip.mp4"), "got:\n{out}");
        assert!(!out.contains("ref_source.mp4"), "got:\n{out}");
        assert!(tmp.path().join("videos/generated_clip.mp4").is_file());
        assert!(!tmp.path().join("videos/ref_source.mp4").exists());

        handle.abort();
    }
}
